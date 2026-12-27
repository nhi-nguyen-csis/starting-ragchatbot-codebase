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
from tests.test_sources import MCP, RETRIEVAL, outline, reply, search, text, tool_calls

CHUNK = "MCP servers expose tools, resources and prompts."


def make_store(**overrides):
    """A store whose search finds one chunk of MCP lesson 1, and whose outlines list that lesson"""
    lessons = [{"lesson_number": 1, "lesson_title": "Why MCP", "lesson_link": "https://example.com/mcp/lesson/1"}]
    store = Mock(
        get_existing_course_titles=Mock(return_value=[MCP, RETRIEVAL]),
        search=Mock(return_value=SearchResults([CHUNK], [{"course_title": MCP, "lesson_number": 1}], [0.1])),
        _resolve_course_name=Mock(return_value=MCP),
        get_all_courses_metadata=Mock(return_value=[{"title": MCP, "lessons": lessons}]),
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

    def tool_results(self, number=1):
        """The tool results sent to Claude in a call, by default the second one"""
        return [block for block in self.call(number)["messages"][-1]["content"] if block["type"] == "tool_result"]

    def tool_choices(self):
        """Whether each call let Claude use tools ("auto") or made it answer ("none")"""
        return [call.kwargs["tool_choice"]["type"] for call in self.create.call_args_list]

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

    def test_results_go_back_in_a_second_call(self):
        first = tool_calls(search(course_name=MCP))
        answer = self.ask(first, reply(text("Tools, resources and prompts", f"{MCP} - Lesson 1")))
        self.assertEqual(answer, "Tools, resources and prompts")
        self.assertEqual(self.create.call_count, 2)

        params = self.call(1)
        self.assertEqual(params["tool_choice"], {"type": "auto"})  # Claude may search once more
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
        self.assertEqual(self.create.call_count, 2)  # parallel calls are one round

    # Two rounds

    def test_second_round_can_use_the_first_rounds_results(self):
        first = tool_calls(outline(MCP), id_prefix="first")
        second = tool_calls(search(query="Why MCP"), id_prefix="second")
        self.assertEqual(self.ask(first, second, reply(text("Found it")), history="User: hi"), "Found it")

        self.assertEqual(self.tool_choices(), ["auto", "auto", "none"])
        self.assertIn("Lesson 1: Why MCP", self.tool_results(1)[0]["content"][1]["content"][0]["text"])
        self.store.search.assert_called_once_with(query="Why MCP", course_name=None, lesson_number=None)

        # The last call contains the question and both rounds, in order
        messages = self.call(2)["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant", "user"])
        self.assertEqual(messages[0]["content"], "What do MCP servers expose?")
        self.assertEqual([messages[1]["content"], messages[3]["content"]], [first.content, second.content])
        self.assertEqual([messages[2]["content"][0]["tool_use_id"], messages[4]["content"][0]["tool_use_id"]],
                         ["first_0", "second_0"])
        for number in (1, 2):
            self.assertEqual(self.call(number)["system"], self.call(0)["system"])
            self.assertEqual(self.call(number)["tools"], self.call(0)["tools"])
        self.assertEqual([len(self.call(number)["messages"]) for number in (0, 1)], [1, 3])

    def test_each_round_can_have_several_calls(self):
        self.ask(tool_calls(search(query="a"), search(query="b"), id_prefix="first"),
                 tool_calls(search(query="c"), search(query="d"), id_prefix="second"), reply(text("All")))
        self.assertEqual([call.kwargs["query"] for call in self.store.search.call_args_list], ["a", "b", "c", "d"])
        self.assertEqual([r["tool_use_id"] for r in self.tool_results(2)], ["second_0", "second_1"])
        self.assertEqual(self.create.call_count, 3)

    def test_third_round_is_never_run(self):
        # Even if a reply asks for tools although they were not allowed
        with redirect_stdout(io.StringIO()):
            answer = self.ask(*[tool_calls(search())] * 5)
        self.assertIn("couldn't find enough information", answer)
        self.assertEqual(self.tool_choices(), ["auto", "auto", "none"])
        self.assertEqual(self.store.search.call_count, 2)

    def test_search_that_finds_nothing_can_be_followed_by_another(self):
        for result in (SearchResults([], [], []), SearchResults.empty("No course found matching 'x'")):
            with self.subTest(result=result):
                self.store.search.side_effect = [result, make_store().search()]
                self.ask(tool_calls(search()), tool_calls(search(course_name=MCP)), reply(text("Tools")))
                self.assertNotIn("is_error", self.tool_results(1)[0])
                self.assertEqual(self.tool_choices(), ["auto", "auto", "none"])

    # Empty replies

    def test_empty_reply_after_the_first_round_is_asked_again_without_tools(self):
        self.assertEqual(self.ask(tool_calls(search()), reply(), reply(text("Tools"))), "Tools")
        self.assertEqual(self.tool_choices(), ["auto", "auto", "none"])
        self.assertEqual(self.tool_results(2), self.tool_results(1))
        self.assertEqual(len(self.call(2)["messages"]), 3)  # without the empty reply
        self.assertEqual(self.store.search.call_count, 1)

    def test_empty_replies_never_need_more_than_three_calls(self):
        for responses in ((tool_calls(search()), reply(), reply()),
                          (tool_calls(search()), tool_calls(search()), reply()),
                          (tool_calls(search()), reply(), tool_calls(search()))):
            with self.subTest(responses=responses), redirect_stdout(io.StringIO()):
                self.assertIn("couldn't find enough information", self.ask(*responses, reply(text("Too late"))))
                self.assertEqual(self.create.call_count, 3)

    # Tool problems

    def test_failure_ends_the_rounds_early(self):
        self.store.search.side_effect = RuntimeError("database is locked")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.ask(tool_calls(search()), reply(text("Sorry"))), "Sorry")
        self.assertEqual(self.tool_choices(), ["auto", "none"])

    def test_one_failure_among_parallel_calls_keeps_the_other_results(self):
        self.store.search.side_effect = [RuntimeError("database is locked"), make_store().search()]
        with redirect_stdout(io.StringIO()):
            self.ask(tool_calls(search(), search()), reply(text("Partly")))
        failed, found = self.tool_results()
        self.assertEqual((failed["tool_use_id"], found["tool_use_id"]), ("tool_0", "tool_1"))
        self.assertTrue(failed["is_error"])
        self.assertNotIn("is_error", found)
        self.assertEqual(found["content"][0]["content"][0]["text"], CHUNK)
        self.assertEqual(self.tool_choices(), ["auto", "none"])

    def test_failure_in_the_second_round_is_still_answered(self):
        self.store.search.side_effect = RuntimeError("database is locked")
        with redirect_stdout(io.StringIO()):
            answer = self.ask(tool_calls(outline(MCP)), tool_calls(search()), reply(text("From the outline")))
        self.assertEqual(answer, "From the outline")
        self.assertTrue(self.tool_results(2)[0]["is_error"])
        self.assertEqual(self.tool_choices(), ["auto", "auto", "none"])

    def test_argument_named_like_a_parameter_is_reported_to_claude(self):
        self.assert_failure_reported_without_details(
            ("search_course_content", {"query": "topic", "tool_name": "x"}), "unexpected keyword")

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
