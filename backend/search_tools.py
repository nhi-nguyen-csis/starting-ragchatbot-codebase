from typing import Dict, Any, List, Optional, Protocol, Union
from abc import ABC, abstractmethod
from vector_store import VectorStore, SearchResults


class ToolError(str):
    """Message for a tool call that failed, which Claude receives as an error result"""


class Tool(ABC):
    """Abstract base class for all tools"""
    
    @abstractmethod
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> Union[str, List[Dict[str, Any]]]:
        """Execute the tool, returning citable search results or a plain message"""
        pass


def _describe_course_name(store: VectorStore) -> str:
    """Describe the course_name parameter, listing the courses that exist"""
    titles = "; ".join(store.get_existing_course_titles())
    return (
        f"Exact title of the course the user means, from: {titles}. "
        "If none of these is the course they asked for, or several could be, pass the user's own wording unchanged"
    )


def _build_search_result(title: str, text: str) -> Dict[str, Any]:
    """Build a search result block that Claude can cite by its title"""
    return {
        "type": "search_result",
        "source": title,
        "title": title,
        "content": [{"type": "text", "text": text}],
        "citations": {"enabled": True}
    }


class CourseSearchTool(Tool):
    """Tool for searching course content with semantic course name matching"""
    
    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources = []  # Track sources from last search
    
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "search_course_content",
            "description": "Search course materials with smart course name matching and lesson filtering",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", 
                        "description": "What to search for in the course content"
                    },
                    "course_name": {
                        "type": "string",
                        "description": _describe_course_name(self.store)
                    },
                    "lesson_number": {
                        "type": "integer",
                        "description": "Specific lesson number to search within (e.g. 1, 2, 3)"
                    }
                },
                "required": ["query"]
            }
        }
    
    def execute(self, query: str, course_name: Optional[str] = None, lesson_number: Optional[int] = None) -> Union[str, List[Dict[str, Any]]]:
        """
        Execute the search tool with given parameters.
        
        Args:
            query: What to search for
            course_name: Optional course filter
            lesson_number: Optional lesson filter
            
        Returns:
            Citable search results or error message
        """
        
        # Claude may send a lesson number as text
        if isinstance(lesson_number, str) and lesson_number.strip().isdigit():
            lesson_number = int(lesson_number)
        if lesson_number is not None and (isinstance(lesson_number, bool) or not isinstance(lesson_number, int)):
            return f"Invalid lesson number '{lesson_number}'. Lesson numbers are whole numbers, such as 1."
        
        # Use the vector store's unified search interface
        results = self.store.search(
            query=query,
            course_name=course_name,
            lesson_number=lesson_number
        )
        
        # Handle errors
        if results.error:
            return results.error
        
        # Handle empty results
        if results.is_empty():
            filter_info = ""
            if course_name:
                filter_info += f" in course '{course_name}'"
            if lesson_number is not None:
                filter_info += f" in lesson {lesson_number}"
            return f"No relevant content found{filter_info}."
        
        # Format and return results
        return self._format_results(results)
    
    def _format_results(self, results: SearchResults) -> List[Dict[str, Any]]:
        """Format search results as citable blocks with course and lesson context"""
        formatted = []
        
        for doc, meta in zip(results.documents, results.metadata):
            course_title = meta.get('course_title', 'unknown')
            lesson_num = meta.get('lesson_number')
            
            # Track source for the UI, listing each lesson only once
            source = course_title
            if lesson_num is not None:
                source += f" - Lesson {lesson_num}"
            if source not in [s["text"] for s in self.last_sources]:
                if lesson_num is not None:
                    link = self.store.get_lesson_link(course_title, lesson_num)
                else:
                    link = self.store.get_course_link(course_title)
                self.last_sources.append({"text": source, "link": link})
            
            formatted.append(_build_search_result(source, doc))
        
        return formatted


class CourseOutlineTool(Tool):
    """Tool for retrieving a course's lessons, optionally with transcript excerpts to summarize"""
    
    CHARS_PER_TOKEN = 4  # Rough estimate, to avoid an extra token counting call
    
    def __init__(self, vector_store: VectorStore, token_budget: int, lesson_tokens: int):
        self.store = vector_store
        self.token_budget = token_budget
        self.lesson_tokens = lesson_tokens
        self.last_sources = []  # Track sources from last lookup
        self.plain_outline = None  # What a plain outline is based on, so it can be reused
    
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "get_course_outline",
            "description": "Get a course's title, link and complete lesson list. Use for questions about a course's outline, syllabus or lesson list. For what a particular lesson covers, use search_course_content with lesson_number instead",
            "input_schema": {
                "type": "object",
                "properties": {
                    "course_name": {
                        "type": "string",
                        "description": _describe_course_name(self.store)
                    },
                    "include_summaries": {
                        "type": "boolean",
                        "description": "True for an outline, syllabus or overview of the whole course. False for simple questions about lesson counts, titles or links"
                    },
                    "plain_outline": {
                        "type": "boolean",
                        "description": "True only if the user wants the standard outline of the whole course and nothing else. False if they also ask or compare anything, want a particular focus, length, format or language, or you need the outline to look something else up"
                    }
                },
                "required": ["course_name", "include_summaries", "plain_outline"]
            }
        }
    
    def execute(self, course_name: str, include_summaries: bool = False, plain_outline: bool = False) -> Union[str, List[Dict[str, Any]]]:
        """
        Execute the outline tool with given parameters.
        
        Args:
            course_name: Course to get the outline for
            include_summaries: Whether to add transcript excerpts for summarizing each lesson
            plain_outline: Whether the user wants only the standard outline, which can be reused
            
        Returns:
            Citable results, one per lesson, or error message
        """
        
        # Resolve the name, then look the course up in the catalog
        course_title = self.store._resolve_course_name(course_name)
        course = next(
            (c for c in self.store.get_all_courses_metadata() if c["title"] == course_title),
            None
        )
        if not course:
            return self.store.get_course_match_error(course_name)
        
        lessons = sorted(course.get("lessons", []), key=lambda lesson: lesson["lesson_number"])
        chunks = self.store.get_lesson_chunks(course_title) if include_summaries else {}
        excerpts = self._get_excerpts(chunks, lessons) if include_summaries else None
        
        # The course details are not tracked as a source, so only lessons are listed in the UI
        details = f"Course: {course_title}\nLink: {course.get('course_link') or 'not available'}\nNumber of lessons: {len(lessons)}"
        if include_summaries and self.token_budget < len(lessons) * self.lesson_tokens / 2:
            details += "\nThis is a long course, so keep each lesson summary to one sentence."
        results = [_build_search_result(course_title, details)]
        
        for lesson in lessons:
            number, link = lesson["lesson_number"], lesson.get("lesson_link")
            text = f"Lesson {number}: {lesson['lesson_title']}\n"
            if excerpts is None:
                text += f"Link: {link or 'not available'}"
            elif excerpts[number]:
                text += "Transcript excerpts:\n" + "\n[...]\n".join(excerpts[number])
            else:
                text += "No transcript available."
            
            source = f"{course_title} - Lesson {number}"
            self.last_sources.append({"text": source, "link": link})
            results.append(_build_search_result(source, text))
        
        if include_summaries and plain_outline:
            self.plain_outline = {
                "course_title": course_title,
                "lesson_titles": [result["title"] for result in results[1:]],
                "transcripts": list(chunks.items())
            }
        return results
    
    def _get_excerpts(self, chunks: Dict[int, List[str]], lessons: List[Dict[str, Any]]) -> Dict[int, List[str]]:
        """Get transcript excerpts for every lesson, sharing the token budget between them"""
        sizes = {l["lesson_number"]: sum(map(len, chunks.get(l["lesson_number"], []))) for l in lessons}
        
        # Go from shortest to longest, so what short lessons don't use is left for longer ones
        excerpts = {}
        remaining = self.token_budget * self.CHARS_PER_TOKEN
        for i, number in enumerate(sorted(sizes, key=sizes.get)):
            share = min(remaining // (len(sizes) - i), self.lesson_tokens * self.CHARS_PER_TOKEN)
            excerpts[number] = self._sample_chunks(chunks.get(number, []), share)
            remaining = max(0, remaining - sum(map(len, excerpts[number])))
        return excerpts
    
    def _sample_chunks(self, chunks: List[str], max_chars: int) -> List[str]:
        """Pick chunks spread evenly over a lesson to fit the limit, but always at least one"""
        total = sum(map(len, chunks))
        if total <= max_chars:
            return chunks
        count = max_chars * len(chunks) // total
        if count <= 1:
            return [chunks[len(chunks) // 2]]
        return [chunks[i * (len(chunks) - 1) // (count - 1)] for i in range(count)]

class ToolManager:
    """Manages available tools for the AI"""
    
    def __init__(self):
        self.tools = {}
        self.cited_sources = set()  # Titles of the results cited in the last response
    
    def register_tool(self, tool: Tool):
        """Register any tool that implements the Tool interface"""
        tool_def = tool.get_tool_definition()
        tool_name = tool_def.get("name")
        if not tool_name:
            raise ValueError("Tool must have a 'name' in its definition")
        self.tools[tool_name] = tool

    
    def get_tool_definitions(self) -> list:
        """Get all tool definitions for Anthropic tool calling"""
        return [tool.get_tool_definition() for tool in self.tools.values()]
    
    def execute_tool(self, tool_name: str, /, **kwargs) -> Union[str, List[Dict[str, Any]]]:
        """Execute a tool by name with given parameters"""
        if tool_name not in self.tools:
            return ToolError(f"Tool '{tool_name}' not found")
        
        try:
            return self.tools[tool_name].execute(**kwargs)
        except Exception as e:
            # Keep the details in the server log; Claude only needs to know that nothing was retrieved
            print(f"Tool {tool_name} failed: {type(e).__name__}: {e}")
            return ToolError(
                f"The {tool_name} tool failed, so no course information was retrieved. Tell the user "
                "the course materials could not be searched, and do not answer from general knowledge."
            )
    
    def record_citations(self, titles: List[str]):
        """Record which tool results the AI cited in its response"""
        self.cited_sources.update(titles)
    
    def get_last_sources(self) -> list:
        """Get the retrieved sources that the last response actually cited"""
        sources = {
            source["text"]: source  # Tools can return the same lesson
            for tool in self.tools.values()
            for source in getattr(tool, 'last_sources', [])
            if source["text"] in self.cited_sources
        }
        return list(sources.values())

    def get_plain_outline(self) -> Optional[Dict[str, Any]]:
        """Get what the last plain outline is based on, if one was requested"""
        for tool in self.tools.values():
            if getattr(tool, 'plain_outline', None):
                return tool.plain_outline
        return None

    def reset_sources(self):
        """Reset citations and the sources and outlines tracked by all tools"""
        self.cited_sources = set()
        for tool in self.tools.values():
            if hasattr(tool, 'plain_outline'):
                tool.plain_outline = None
            if hasattr(tool, 'last_sources'):
                tool.last_sources = []