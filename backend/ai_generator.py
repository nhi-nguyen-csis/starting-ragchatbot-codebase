import hashlib
import json
import anthropic
from typing import List, Optional, Dict, Any
from search_tools import ToolError

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""
    
    # Rounds of tool calls per query. A query makes at most one more API request than this
    MAX_TOOL_ROUNDS = 2
    
    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to a comprehensive search tool for course information.

Search Tool Usage:
- Use the search tool **only** for questions about specific course content or detailed educational materials
- Use the get_course_outline tool for questions about a course's outline, syllabus or lesson list, and always give the course title, the course link, and the exact number and title of every lesson
- When the outline includes transcript excerpts, give each lesson's number, title and a summary of at least two and at most three sentences, based only on that lesson's excerpts. If a lesson has no transcript, say that no summary is available
- **At most two rounds of tool calls per query.** Use a second round only when it depends on the first one's results, such as getting a course outline to find a lesson's title and then searching for that topic, or when the first search found nothing useful. Otherwise answer after one round
- Request lookups that don't depend on each other together, in the same round
- Synthesize search results into accurate, fact-based responses
- If the searches yield no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without searching
- **Course-specific questions**: Look up what you need first, then answer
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
        
        Claude can use tools for up to MAX_TOOL_ROUNDS rounds, seeing the results of
        each round before the next. A failed tool call ends the rounds early.
        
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
        
        for round_number in range(1, self.MAX_TOOL_ROUNDS + 1):
            if response.stop_reason != "tool_use" or not tool_manager:
                break
            tool_results = self._run_tools(response, tool_manager)
            
            # A plain outline is the whole answer, so it can be reused, unless other tool results are needed as well
            if round_number == 1 and len(tool_results) == 1 and self.outline_cache:
                outline = tool_manager.get_plain_outline()
                if outline:
                    final_params = self._add_tool_round(api_params, response, tool_results, is_last=True)
                    return self._answer_plain_outline(outline, final_params, tool_manager)
            
            is_last = round_number == self.MAX_TOOL_ROUNDS or any(r.get("is_error") for r in tool_results)
            next_params = self._add_tool_round(api_params, response, tool_results, is_last)
            next_response = self.client.messages.create(**next_params)
            
            # Claude can end its turn without writing anything, so ask again without offering tools
            if not is_last and next_response.stop_reason == "end_turn" and not any(
                block.type == "text" and block.text for block in next_response.content
            ):
                is_last = True
                next_params = self._add_tool_round(api_params, response, tool_results, is_last)
                next_response = self.client.messages.create(**next_params)
            
            api_params, response = next_params, next_response
            if is_last:
                break
        
        # Only the final response is shown, so only its citations count
        if tool_manager:
            tool_manager.record_citations(self._extract_cited_titles(response))
        return self._extract_text(response)
    
    def _run_tools(self, response, tool_manager) -> List[Dict[str, Any]]:
        """Execute every tool call in a response, returning one result block for each"""
        tool_results = []
        for content_block in response.content:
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
        return tool_results
    
    def _add_tool_round(self, api_params: Dict[str, Any], response, tool_results: List[Dict[str, Any]],
                        is_last: bool) -> Dict[str, Any]:
        """
        Build the request that sends tool results back to Claude, without changing the earlier request.
        
        Args:
            api_params: Parameters of the request that led to the tool calls
            response: The response containing the tool calls
            tool_results: One result block for each tool call
            is_last: Whether Claude must answer now instead of calling more tools
            
        Returns:
            API parameters for the next request
        """
        # Ask for the answer explicitly because Claude can otherwise end its turn without writing one
        if is_last:
            instruction = "Answer the question now using these results. If they don't cover it, say so."
        else:
            instruction = (
                "If these results are enough, answer the question now. If answering needs another lookup "
                "that depends on them, make that tool call now instead. If they don't cover it, say so."
            )
        
        # Keep the tools defined even when no more calls are allowed, because the messages refer to them
        return {
            **api_params,
            "messages": [
                *api_params["messages"],
                {"role": "assistant", "content": response.content},
                {"role": "user", "content": [*tool_results, {"type": "text", "text": instruction}]}
            ],
            "tool_choice": {"type": "none" if is_last else "auto"}
        }
    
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