import hashlib
import json
import anthropic
from typing import List, Optional, Dict, Any
from search_tools import ToolError

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""
    
    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to a comprehensive search tool for course information.

Search Tool Usage:
- Use the search tool **only** for questions about specific course content or detailed educational materials
- Use the get_course_outline tool for questions about a course's outline, syllabus or lesson list, and always give the course title, the course link, and the exact number and title of every lesson
- When the outline includes transcript excerpts, give each lesson's number, title and a summary of at least two and at most three sentences, based only on that lesson's excerpts. If a lesson has no transcript, say that no summary is available
- **One search per query maximum**
- Synthesize search results into accurate, fact-based responses
- If search yields no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without searching
- **Course-specific questions**: Search first, then answer
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, search explanations, or question-type analysis
 - Do not mention "based on the search results"


All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""
    
    def __init__(self, api_key: str, model: str, outline_cache=None):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.outline_cache = outline_cache
        
        # Pre-build base API parameters
        self.base_params = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 4096  # Room for a summary of every lesson in an outline
        }
    
    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None) -> str:
        """
        Generate AI response with optional tool usage and conversation context.
        
        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools
            
        Returns:
            Generated response as string
        """
        
        # Build system content efficiently - avoid string ops when possible
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history 
            else self.SYSTEM_PROMPT
        )
        
        # Prepare API call parameters efficiently
        api_params = {
            **self.base_params,
            "messages": [{"role": "user", "content": query}],
            "system": system_content
        }
        
        # Add tools if available
        if tools:
            api_params["tools"] = tools
            api_params["tool_choice"] = {"type": "auto"}
        
        # Get response from Claude
        response = self.client.messages.create(**api_params)
        
        # Handle tool execution if needed
        if response.stop_reason == "tool_use" and tool_manager:
            return self._handle_tool_execution(response, api_params, tool_manager)
        
        # Return direct response
        return self._extract_text(response)
    
    def _handle_tool_execution(self, initial_response, base_params: Dict[str, Any], tool_manager):
        """
        Handle execution of tool calls and get follow-up response.
        
        Args:
            initial_response: The response containing tool use requests
            base_params: Base API parameters
            tool_manager: Manager to execute tools
            
        Returns:
            Final response text after tool execution
        """
        # Start with existing messages
        messages = base_params["messages"].copy()
        
        # Add AI's tool use response
        messages.append({"role": "assistant", "content": initial_response.content})
        
        # Execute all tool calls and collect results
        tool_results = []
        for content_block in initial_response.content:
            if content_block.type == "tool_use":
                tool_result = tool_manager.execute_tool(
                    content_block.name, 
                    **content_block.input
                )
                
                result_block = {
                    "type": "tool_result",
                    "tool_use_id": content_block.id,
                    "content": tool_result
                }
                if isinstance(tool_result, ToolError):
                    result_block["is_error"] = True
                tool_results.append(result_block)
        
        # Add tool results as single message, asking for the answer explicitly because
        # Claude can otherwise end its turn without writing one
        if tool_results:
            tool_results.append({
                "type": "text",
                "text": "Answer the question now using these results. If they don't cover it, say so."
            })
            messages.append({"role": "user", "content": tool_results})
        
        # Prepare final API call, keeping the tools defined but not allowing more calls
        final_params = {
            **base_params,
            "messages": messages,
            "tool_choice": {"type": "none"}
        }
        
        # A plain outline can be reused, unless other tool results are needed as well
        outline = tool_manager.get_plain_outline()
        tool_calls = [block for block in initial_response.content if block.type == "tool_use"]
        if outline and self.outline_cache and len(tool_calls) == 1:
            return self._answer_plain_outline(outline, final_params, tool_manager)
        
        # Get final response
        final_response = self.client.messages.create(**final_params)
        tool_manager.record_citations(self._extract_cited_titles(final_response))
        return self._extract_text(final_response)
    
    def _answer_plain_outline(self, outline: Dict[str, Any], final_params: Dict[str, Any], tool_manager) -> str:
        """
        Reuse a course's saved outline, or generate and save it.
        
        Args:
            outline: Course title, lesson titles and transcripts the outline is based on
            final_params: API parameters for generating the answer
            tool_manager: Manager that records the citations
            
        Returns:
            The course outline
        """
        course_title, lesson_titles = outline["course_title"], outline["lesson_titles"]
        
        # Leave out the user's wording and conversation, because others will see this outline too
        question = f'Answer this question about course materials: What is the outline of the "{course_title}" course?'
        final_params["system"] = self.SYSTEM_PROMPT
        tool_call = [block for block in final_params["messages"][1]["content"] if block.type == "tool_use"]
        final_params["messages"][:2] = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": tool_call}
        ]
        
        # Anything that affects the outline changes the fingerprint, including the full transcripts
        tool_results = [block.get("content") or block.get("text") for block in final_params["messages"][-1]["content"]]
        fingerprint = hashlib.sha256(json.dumps(
            [self.base_params, self.SYSTEM_PROMPT, question, tool_results, outline["transcripts"]]
        ).encode()).hexdigest()
        
        answer = self.outline_cache.get(course_title, fingerprint)
        if answer:
            tool_manager.record_citations(lesson_titles)
            return answer
        
        response = self.client.messages.create(**final_params)
        cited_titles = self._extract_cited_titles(response)
        tool_manager.record_citations(cited_titles)
        answer = self._extract_text(response)
        
        # Only save a finished outline that covers every lesson
        if response.stop_reason == "end_turn" and lesson_titles and set(lesson_titles) <= set(cited_titles):
            self.outline_cache.save(course_title, fingerprint, answer)
        return answer
    
    def _extract_cited_titles(self, response) -> List[str]:
        """Get the titles of the search results cited in a response"""
        return [
            citation.title
            for block in response.content if block.type == "text"
            for citation in (getattr(block, "citations", None) or [])
        ]
    
    def _extract_text(self, response) -> str:
        """Get the text from a response, which can validly contain no text blocks"""
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text:
            print(f"Claude returned no text (stop_reason: {response.stop_reason})")
            return "I couldn't find enough information in the course materials to answer that."
        if response.stop_reason == "max_tokens":
            text += "\n\n*This answer was cut short because it was too long. Try asking about specific lessons.*"
        return text