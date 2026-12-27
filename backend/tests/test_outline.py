"""
Tests for course outlines: which transcript text is sent to Claude, and how much.

Run from backend/:  uv run python -m unittest discover -s tests
No network or API key is needed: Claude and the vector store are faked.
"""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from ai_generator import AIGenerator
from outline_cache import OutlineCache
from search_tools import CourseOutlineTool, ToolManager
from tests.test_sources import outline, reply, text, tool_calls


def make_store(chunks, links=True):
    """A store with one course; chunks maps lesson number to its transcript chunks"""
    lessons = [{"lesson_number": n, "lesson_title": f"Topic {n}", "lesson_link": f"https://example.com/{n}" if links else None}
               for n in chunks]
    return Mock(
        _resolve_course_name=Mock(return_value="Course"),
        get_existing_course_titles=Mock(return_value=["Course"]),
        get_all_courses_metadata=Mock(return_value=[{"title": "Course", "course_link": None, "lessons": lessons}]),
        get_lesson_chunks=Mock(return_value={n: c for n, c in chunks.items() if c}),
    )


def make_chunks(lesson, count):
    """Chunks of 400 characters (100 tokens) that say which lesson and position they are from"""
    return [f"<{lesson}.{i}>".ljust(400, "x") for i in range(count)]


def run(store, include_summaries=True, budget=8000, per_lesson=750):
    """Returns the course details and a {lesson title: text} dict"""
    tool = CourseOutlineTool(store, budget, per_lesson)
    results = tool.execute(course_name="Course", include_summaries=include_summaries)
    return results[0]["content"][0]["text"], {r["title"]: r["content"][0]["text"] for r in results[1:]}


class OutlineTests(unittest.TestCase):
    def test_simple_questions_do_not_load_transcripts(self):
        store = make_store({0: make_chunks(0, 5)})
        _, lessons = run(store, include_summaries=False)
        store.get_lesson_chunks.assert_not_called()
        self.assertEqual(lessons["Course - Lesson 0"], "Lesson 0: Topic 0\nLink: https://example.com/0")

    def test_lessons_are_ordered_and_keep_their_own_transcript(self):
        _, lessons = run(make_store({n: make_chunks(n, 3) for n in (10, 2, 0)}))
        self.assertEqual(list(lessons), [f"Course - Lesson {n}" for n in (0, 2, 10)])
        for number in (0, 2, 10):
            text = lessons[f"Course - Lesson {number}"]
            self.assertEqual(text.count("<"), 3)
            self.assertEqual(text.count(f"<{number}."), 3)

    def test_short_course_stays_below_budget(self):
        _, lessons = run(make_store({n: make_chunks(n, 50) for n in range(3)}))
        self.assertLessEqual(sum(t.count("<") for t in lessons.values()) * 100, 3 * 750)

    def test_budget_is_shared_fairly(self):
        # Room for 10 chunks: the short lessons (1 and 2) are complete, the long ones split the other 7
        _, lessons = run(make_store({0: make_chunks(0, 50), 1: make_chunks(1, 1), 2: make_chunks(2, 50),
                                     3: make_chunks(3, 2)}), budget=1000)
        counts = [text.count("<") for text in lessons.values()]
        self.assertEqual((counts[1], counts[3]), (1, 2))
        self.assertEqual((counts[0], counts[2]), (3, 4))

    def test_excerpts_span_the_whole_lesson(self):
        _, lessons = run(make_store({0: make_chunks(0, 50)}))
        self.assertIn("<0.0>", lessons["Course - Lesson 0"])
        self.assertIn("<0.49>", lessons["Course - Lesson 0"])

    def test_long_course_keeps_every_lesson(self):
        details, lessons = run(make_store({n: make_chunks(n, 20) for n in range(200)}))
        self.assertEqual(len(lessons), 200)
        self.assertTrue(all(text.count("<") == 1 for text in lessons.values()))
        self.assertIn("one sentence", details)

    def test_missing_transcript_and_link(self):
        _, lessons = run(make_store({0: make_chunks(0, 1), 1: []}, links=False))
        self.assertIn("No transcript available", lessons["Course - Lesson 1"])
        self.assertNotIn("No transcript available", lessons["Course - Lesson 0"])

    def test_cut_short_answer_says_so(self):
        answer = AIGenerator("key", "model")._extract_text(
            SimpleNamespace(stop_reason="max_tokens", content=[SimpleNamespace(type="text", text="Lesson 0")]))
        self.assertTrue(answer.startswith("Lesson 0"))
        self.assertIn("cut short", answer)


class OutlineCacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "outlines.json")
        self.chunks = {0: make_chunks(0, 20), 1: make_chunks(1, 2)}

    def ask(self, cited=(0, 1), stop_reason="end_turn", plain=True, model="model", history=None, calls=1, error=None):
        """Ask for the outline; returns the answer and how many times it was generated (0 or 1)"""
        manager = ToolManager()
        manager.register_tool(CourseOutlineTool(make_store(self.chunks), 8000, 750))
        generator = AIGenerator("key", model, OutlineCache(self.path))
        tool_use = SimpleNamespace(stop_reason="tool_use", content=[SimpleNamespace(type="text", text="As you said")] + [
            SimpleNamespace(type="tool_use", id=str(i), name="get_course_outline",
                            input={"course_name": "Course", "include_summaries": True, "plain_outline": plain})
            for i in range(calls)])
        citations = [SimpleNamespace(title=f"Course - Lesson {n}") for n in cited]
        written = SimpleNamespace(stop_reason=stop_reason, content=[
            SimpleNamespace(type="text", text="The outline", citations=citations)])
        generator.client = Mock()
        generator.client.messages.create.side_effect = [tool_use, error or written]
        answer = generator.generate_response("My question", history, manager.get_tool_definitions(), manager)
        self.create = generator.client.messages.create
        self.sources = [s["text"] for s in manager.get_last_sources()]
        return answer, self.create.call_count - 1

    def test_unchanged_outline_is_generated_once(self):
        self.assertEqual(self.ask(), ("The outline", 1))
        self.assertEqual(self.ask(), ("The outline", 0))
        self.assertEqual(self.sources, ["Course - Lesson 0", "Course - Lesson 1"])

    def test_any_transcript_change_regenerates_only_once(self):
        self.ask()
        sampled = CourseOutlineTool(None, 8000, 750)._sample_chunks(self.chunks[0], 3000)
        index = next(i for i, chunk in enumerate(self.chunks[0]) if chunk not in sampled)
        self.chunks[0][index] = self.chunks[0][index][:-1] + "y"  # not even part of the excerpts
        self.assertEqual(self.ask()[1], 1)
        self.assertEqual(self.ask()[1], 0)

    def test_model_change_regenerates(self):
        self.ask()
        self.assertEqual(self.ask(model="other")[1], 1)

    def test_customized_questions_neither_use_nor_fill_the_cache(self):
        self.ask(plain=False)
        self.assertFalse(os.path.exists(self.path))
        self.ask()
        self.assertEqual(self.ask(plain=False)[1], 1)
        self.assertEqual(self.create.call_args.kwargs["messages"][0]["content"], "My question")
        self.assertEqual(self.ask(calls=2)[1], 1)  # other results are needed as well

    def ask_in_rounds(self, *responses):
        """Ask a question with Claude's responses scripted; returns the answer"""
        manager = ToolManager()
        manager.register_tool(CourseOutlineTool(make_store(self.chunks), 8000, 750))
        generator = AIGenerator("key", "model", OutlineCache(self.path))
        generator.client = Mock()
        generator.client.messages.create.side_effect = list(responses)
        self.create = generator.client.messages.create
        return generator.generate_response("My question", None, manager.get_tool_definitions(), manager)

    def test_saved_outline_does_not_end_a_question_that_needs_more(self):
        self.ask()  # saves the outline
        plain = outline("Course", include_summaries=True, plain=True)
        not_plain = outline("Course", include_summaries=True)
        for name, first in (("outline needed for a lookup", tool_calls(not_plain)),
                            ("outline with another call", tool_calls(plain, not_plain))):
            with self.subTest(name):
                answer = self.ask_in_rounds(first, tool_calls(not_plain), reply(text("Compared")))
                self.assertEqual((answer, self.create.call_count), ("Compared", 3))

    def test_plain_outline_in_the_second_round_does_not_use_the_cache(self):
        plain = tool_calls(outline("Course", include_summaries=True, plain=True))
        written = reply(text("My answer", "Course - Lesson 0", "Course - Lesson 1"))
        self.assertEqual(self.ask_in_rounds(tool_calls(outline("Course")), plain, written), "My answer")
        self.assertFalse(os.path.exists(self.path))

        self.ask()  # saves the outline
        self.assertEqual(self.ask_in_rounds(tool_calls(outline("Course")), plain, written), "My answer")
        self.assertEqual(self.create.call_args.kwargs["messages"][0]["content"], "My question")

    def test_incomplete_or_failed_outlines_are_not_saved(self):
        for case in ({"cited": (0,)}, {"cited": ()}, {"stop_reason": "max_tokens"}, {"stop_reason": "refusal"}):
            with self.subTest(case=case):
                self.ask(**case)
                self.assertFalse(os.path.exists(self.path))
        with self.assertRaises(RuntimeError):
            self.ask(error=RuntimeError("API failed"))
        self.assertFalse(os.path.exists(self.path))

    def test_saved_outline_does_not_contain_the_users_conversation(self):
        self.ask(history="User: a private remark")
        sent = str(self.create.call_args.kwargs)
        self.assertNotIn("private remark", sent)
        self.assertNotIn("My question", sent)
        self.assertNotIn("As you said", sent)

    def test_damaged_cache_file_is_replaced(self):
        for content in ("", "{broken", "[]", '{"Course": 1}', '{"Course": {"fingerprint": null}}', "\udcff"):
            with self.subTest(content=content):
                with open(self.path, "w", errors="surrogateescape") as file:
                    file.write(content)
                self.assertEqual(self.ask(), ("The outline", 1))
                self.assertEqual(self.ask(), ("The outline", 0))

    def test_unwritable_cache_still_answers(self):
        self.path = os.path.join(self.path, "missing", "outlines.json")
        self.assertEqual(self.ask(), ("The outline", 1))


if __name__ == "__main__":
    unittest.main()
