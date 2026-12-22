"""
Tests for how AIGenerator calls the search tool and passes its results back to Claude.

Run from backend/:  uv run python -m unittest tests.test_ai_generator
No network or API key is needed: the Anthropic client is a mock.
"""
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock

from ai_generator import AIGenerator
from search_tools import CourseOutlineTool, CourseSearchTool, ToolManager
from vector_store import SearchResults
from tests.test_sources import MCP, RETRIEVAL, reply, search, text, tool_calls

CHUNK = "MCP servers expose tools, resources and prompts."


def make_store(**overrides):
    """A store whose search finds one chunk of MCP lesson 1"""
    store = Mock(
        get_existing_course_titles=Mock(return_value=[MCP, RETRIEVAL]),
        search=Mock(return_value=SearchResults([CHUNK], [{"course_title": MCP, "lesson_number": 1}], [0.1])),
        get_lesson_link=Mock(return_value="https://example.com/mcp/lesson/1"),
    )
    store.configure_mock(**overrides)
    return store


class AIGeneratorSearchTests(unittest.TestCase):
    def setUp(self):
        self.store = make_store()
        self.manager = ToolManager()
        self.manager.register_tool(CourseSearchTool(self.store))
        self.manager.register_tool(CourseOutlineTool(self.store, 8000, 750))
        self.generator = AIGenerator("fake-key", "model")

    def ask(self, *responses, history=None):
        """Ask a question with Claude's responses scripted; returns the answer"""
        self.generator.client = Mock()
        self.generator.client.messages.create.side_effect = list(responses)
        self.create = self.generator.client.messages.create
        return self.generator.generate_response("What do MCP servers expose?", history,
                                                self.manager.get_tool_definitions(), self.manager)

    def call(self, number):
        return self.create.call_args_list[number].kwargs

    def tool_results(self):
        """The tool results sent to Claude in the second call"""
        return [block for block in self.call(1)["messages"][-1]["content"] if block["type"] == "tool_result"]

    # First call

    def test_first_call_offers_both_tools(self):
        self.ask(reply(text("Hello")), history="User: hi\nAssistant: hello")
        params = self.call(0)
        self.assertEqual([tool["name"] for tool in params["tools"]], ["search_course_content", "get_course_outline"])
        self.assertEqual(params["tool_choice"], {"type": "auto"})
        self.assertEqual(params["messages"], [{"role": "user", "content": "What do MCP servers expose?"}])
        self.assertTrue(params["system"].startswith(AIGenerator.SYSTEM_PROMPT))
        self.assertIn("Previous conversation:\nUser: hi\nAssistant: hello", params["system"])

    def test_direct_answer_makes_one_call_and_runs_no_tool(self):
        self.assertEqual(self.ask(reply(text("4"))), "4")
        self.assertEqual(self.create.call_count, 1)
        self.store.search.assert_not_called()

    # Running the search tool

    def test_search_runs_with_claudes_arguments(self):
        self.ask(tool_calls(search(course_name=MCP, lesson_number=1)), reply(text("Tools")))
        self.store.search.assert_called_once_with(query="topic", course_name=MCP, lesson_number=1)

    def test_results_go_back_in_a_final_call_without_tools(self):
        first = tool_calls(search(course_name=MCP))
        answer = self.ask(first, reply(text("Tools, resources and prompts", f"{MCP} - Lesson 1")))
        self.assertEqual(answer, "Tools, resources and prompts")
        self.assertEqual(self.create.call_count, 2)

        params = self.call(1)
        self.assertEqual(params["tool_choice"], {"type": "none"})
        self.assertEqual(params["messages"][1], {"role": "assistant", "content": first.content})
        [result] = self.tool_results()
        self.assertEqual(result["tool_use_id"], "tool_0")
        self.assertEqual(result["content"][0]["title"], f"{MCP} - Lesson 1")
        self.assertEqual(result["content"][0]["content"][0]["text"], CHUNK)
        self.assertEqual([s["text"] for s in self.manager.get_last_sources()], [f"{MCP} - Lesson 1"])

    def test_every_tool_call_gets_a_result(self):
        self.ask(tool_calls(search(course_name=MCP), search(course_name=RETRIEVAL)), reply(text("Both")))
        self.assertEqual([r["tool_use_id"] for r in self.tool_results()], ["tool_0", "tool_1"])
        self.assertEqual(self.store.search.call_count, 2)

    # Tool problems

    def test_unknown_tool_is_reported_to_claude(self):
        self.ask(tool_calls(("delete_everything", {})), reply(text("Sorry")))
        [result] = self.tool_results()
        self.assertEqual(result["content"], "Tool 'delete_everything' not found")
        self.assertTrue(result["is_error"])

    def assert_failure_reported_without_details(self, call, detail):
        """The question is still answered; Claude gets a short error, and the details stay in the log"""
        with redirect_stdout(io.StringIO()) as log:
            self.assertEqual(self.ask(tool_calls(call), reply(text("Sorry"))), "Sorry")
        [result] = self.tool_results()
        self.assertTrue(result["is_error"])
        self.assertIn("no course information was retrieved", result["content"])
        self.assertIn("do not answer from general knowledge", result["content"])
        self.assertNotIn(detail, result["content"])
        self.assertIn(detail, log.getvalue())
        self.assertEqual(self.manager.get_last_sources(), [])

    def test_failing_tool_is_reported_to_claude(self):
        self.store.search.side_effect = RuntimeError("database is locked at /secret/path")
        self.assert_failure_reported_without_details(search(course_name=MCP), "/secret/path")

    def test_unexpected_tool_argument_is_reported_to_claude(self):
        self.assert_failure_reported_without_details(
            ("search_course_content", {"query": "topic", "course_title": MCP}), "course_title")

    def test_successful_results_are_not_marked_as_errors(self):
        self.ask(tool_calls(search(course_name=MCP)), reply(text("Tools")))
        self.assertNotIn("is_error", self.tool_results()[0])


if __name__ == "__main__":
    unittest.main()
