"""
Regression tests for source attribution: an answer may only list sources it used.

Run from backend/:  uv run python -m unittest discover -s tests
No network or API key is needed: Claude is faked and embeddings are a stub.
"""
import asyncio
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import anthropic
import httpx
from chromadb import EmbeddingFunction
from fastapi.testclient import TestClient

from config import config

MCP = "MCP: Build Rich-Context AI Apps with Anthropic"
COMPUTER_USE = "Building Towards Computer Use with Anthropic"
RETRIEVAL = "Advanced Retrieval for AI with Chroma"


class StubEmbedding(EmbeddingFunction):
    """Letter counts: like real embeddings, there is always a nearest neighbour"""
    def __init__(self, model_name=None):
        pass

    def __call__(self, input):
        return [[float(text.lower().count(c)) + 0.1 for c in "abcdefghijklmnopqrstuvwxyz"] for text in input]


def course_link(title):
    return f"https://example.com/{title.split()[0].strip(':').lower()}"


def lesson_link(title, number):
    return f"{course_link(title)}/lesson/{number}"


def lesson_titles(title):
    return [f"{title} - Lesson {number}" for number in range(3)]


def write_course(folder, title):
    lines = [f"Course Title: {title}", f"Course Link: {course_link(title)}", "Course Instructor: Someone", ""]
    for number in range(3):
        lines += [f"Lesson {number}: Topic {number}", f"Lesson Link: {lesson_link(title, number)}",
                  f"This is the transcript of lesson {number}. " * 40, ""]
    with open(os.path.join(folder, f"{title.split()[0].strip(':')}.txt"), "w") as file:
        file.write("\n".join(lines))


def text(value, *cited):
    citations = [SimpleNamespace(type="search_result_location", title=title) for title in cited] or None
    return SimpleNamespace(type="text", text=value, citations=citations)


def reply(*blocks):
    return SimpleNamespace(stop_reason="end_turn", content=list(blocks))


def tool_calls(*calls, id_prefix="tool"):
    return SimpleNamespace(stop_reason="tool_use", content=[
        SimpleNamespace(type="tool_use", id=f"{id_prefix}_{i}", name=name, input=args)
        for i, (name, args) in enumerate(calls)
    ])


def outline(course_name, include_summaries=False, plain=False):
    return "get_course_outline", {"course_name": course_name, "include_summaries": include_summaries,
                                  "plain_outline": plain}


def search(**args):
    return "search_course_content", {"query": "topic", **args}


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        for title in (MCP, COMPUTER_USE, RETRIEVAL):
            write_course(folder.name, title)

        # app.py builds the RAG system on import, so point it at a temporary database
        with patch.object(config, "CHROMA_PATH", os.path.join(folder.name, "db")), \
             patch.object(config, "OUTLINE_CACHE_PATH", os.path.join(folder.name, "outlines.json")), \
             patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction", StubEmbedding):
            import app
        cls.rag = app.rag_system
        cls.rag.add_course_folder(folder.name)
        cls.api = TestClient(app.app)

    def ask(self, *responses, session_id=None):
        """Send a question with Claude's responses scripted; returns the API response"""
        self.requests = []
        queue = list(responses)

        def create(**params):
            self.requests.append(params)
            response = queue.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        self.rag.ai_generator.client = SimpleNamespace(messages=SimpleNamespace(create=create))
        return self.api.post("/api/query", json={"query": "question", "session_id": session_id})

    def sources(self, *responses):
        response = self.ask(*responses)
        self.assertEqual(response.status_code, 200)
        return response.json()["sources"]

    def tool_result(self):
        """What the first tool call sent back to Claude"""
        return self.requests[1]["messages"][-1]["content"][0]["content"]

    # Valid questions

    def test_outline_links_to_every_lesson_in_order(self):
        for summaries in (False, True):
            with self.subTest(include_summaries=summaries):
                found = self.sources(tool_calls(outline(MCP, summaries)),
                                     reply(text("Lessons", MCP, *lesson_titles(MCP))))
                # The course itself is cited too, but only lessons are listed
                self.assertEqual(found, [{"text": f"{MCP} - Lesson {n}", "link": lesson_link(MCP, n)}
                                         for n in range(3)])

    def test_outline_lists_only_cited_lessons(self):
        found = self.sources(tool_calls(outline(MCP)), reply(text("One", f"{MCP} - Lesson 1")))
        self.assertEqual([s["text"] for s in found], [f"{MCP} - Lesson 1"])

    def test_lesson_from_both_tools_is_listed_once(self):
        found = self.sources(tool_calls(outline(MCP), search(course_name=MCP, lesson_number=1)),
                             reply(text("One", f"{MCP} - Lesson 1")))
        self.assertEqual([s["text"] for s in found], [f"{MCP} - Lesson 1"])

    def test_lesson_links_to_lesson_without_duplicates(self):
        source = f"{MCP} - Lesson 1"
        found = self.sources(tool_calls(search(course_name=MCP, lesson_number=1)),
                             reply(text("One", source), text("two", source, source)))
        self.assertGreater(len(self.tool_result()), 1)  # several chunks of the same lesson
        self.assertEqual(found, [{"text": source, "link": lesson_link(MCP, 1)}])

    def test_sources_from_every_tool_call_are_kept(self):
        found = self.sources(tool_calls(outline(MCP), outline(RETRIEVAL), search(course_name=MCP, lesson_number=2)),
                             reply(text("Both", *lesson_titles(MCP), *lesson_titles(RETRIEVAL))))
        self.assertCountEqual([s["text"] for s in found], lesson_titles(MCP) + lesson_titles(RETRIEVAL))

    # Nonexistent and ambiguous courses

    def test_nonexistent_course_has_no_sources(self):
        for name in ("Underwater Basket Weaving", "Machine Learning", "Building AI Agents", "the course", ""):
            with self.subTest(name=name):
                self.assertIsNone(self.rag.vector_store._resolve_course_name(name))
                self.assertEqual(self.sources(tool_calls(outline(name)), reply(text("Not found"))), [])
                self.assertIn("No course found", self.tool_result())

    def test_lesson_of_nonexistent_course_returns_no_content(self):
        found = self.sources(tool_calls(search(course_name="Kubernetes", lesson_number=2)), reply(text("Not found")))
        self.assertEqual(found, [])
        self.assertIn("No course found matching 'Kubernetes'", self.tool_result())

    def test_ambiguous_course_lists_candidates(self):
        for call in (outline("Anthropic course"), search(course_name="anthropic")):
            with self.subTest(call=call):
                self.assertEqual(self.sources(tool_calls(call), reply(text("Which one?"))), [])
                self.assertIn("more than one course", self.tool_result())
                self.assertIn(MCP, self.tool_result())
                self.assertIn(COMPUTER_USE, self.tool_result())
                self.assertNotIn(RETRIEVAL, self.tool_result())

    def test_partial_names_still_resolve(self):
        for name, title in (("MCP", MCP), ("the mcp course", MCP), ("computer use", COMPUTER_USE),
                            ("Chroma", RETRIEVAL), (MCP.upper(), MCP)):
            with self.subTest(name=name):
                self.assertEqual(self.rag.vector_store._resolve_course_name(name), title)

    # Attribution

    def test_retrieved_but_uncited_results_are_not_sources(self):
        self.assertEqual(self.sources(tool_calls(search()), reply(text("No course covers that"))), [])
        self.assertIsInstance(self.tool_result(), list)  # the search did return results

    def test_only_cited_results_are_sources(self):
        self.ask(tool_calls(search()), reply(text("x")))
        titles = [block["title"] for block in self.tool_result()]
        found = self.sources(tool_calls(search()), reply(text("Answer", titles[0])))
        self.assertEqual([s["text"] for s in found], [titles[0]])

    def test_sources_cited_from_both_rounds_are_listed(self):
        first, second = f"{MCP} - Lesson 1", f"{RETRIEVAL} - Lesson 2"
        found = self.sources(tool_calls(search(course_name=MCP, lesson_number=1)),
                             tool_calls(search(course_name=RETRIEVAL, lesson_number=2)),
                             reply(text("Both", first, second)))
        self.assertCountEqual(found, [{"text": first, "link": lesson_link(MCP, 1)},
                                      {"text": second, "link": lesson_link(RETRIEVAL, 2)}])

    def test_only_the_final_answers_citations_are_sources(self):
        # The outline was only used to find what to search for, and is cited in text the user never sees
        second_round = tool_calls(search(course_name=RETRIEVAL, lesson_number=2))
        second_round.content.insert(0, text("Lesson 1 is about X", f"{MCP} - Lesson 1"))
        found = self.sources(tool_calls(outline(MCP)), second_round, reply(text("Found", f"{RETRIEVAL} - Lesson 2")))
        self.assertEqual([s["text"] for s in found], [f"{RETRIEVAL} - Lesson 2"])

    def test_general_question_has_no_sources(self):
        self.assertEqual(self.sources(reply(text("4"))), [])

    def test_final_call_asks_for_an_answer(self):
        # Without both of these, Claude often returned an empty reply to citable results
        self.sources(tool_calls(outline(MCP)), tool_calls(search(course_name=MCP)), reply(text("Lessons", MCP)))
        final = self.requests[2]
        self.assertEqual(final["tools"], self.requests[0]["tools"])
        self.assertEqual(final["tool_choice"], {"type": "none"})
        self.assertEqual(final["messages"][-1]["content"][-1]["type"], "text")

    # Sources from earlier questions

    def test_sources_do_not_carry_over(self):
        session = self.ask(tool_calls(outline(MCP)), reply(text("Lessons", *lesson_titles(MCP)))).json()["session_id"]
        self.assertEqual(self.ask(reply(text("4")), session_id=session).json()["sources"], [])
        self.assertIn("Assistant: Lessons", self.requests[0]["system"])

    def test_reused_outline_keeps_sources_and_history(self):
        request = tool_calls(outline(MCP, include_summaries=True, plain=True))
        first = self.ask(request, reply(text("Saved outline", *lesson_titles(MCP)))).json()
        again = self.ask(request).json()  # no second response scripted, so a second call would fail
        self.assertEqual(len(self.requests), 1)
        self.assertEqual((again["answer"], again["sources"]), ("Saved outline", first["sources"]))
        self.assertEqual([s["link"] for s in again["sources"]], [lesson_link(MCP, n) for n in range(3)])

        self.assertEqual(self.ask(reply(text("4")), session_id=again["session_id"]).json()["sources"], [])
        self.assertIn("User: question\nAssistant: Saved outline", self.requests[0]["system"])

    def test_deleted_session_is_forgotten(self):
        session = self.ask(reply(text("first answer"))).json()["session_id"]
        other = self.ask(reply(text("other answer"))).json()["session_id"]
        for _ in range(2):  # deleting again, or an unknown session, is harmless
            self.assertEqual(self.api.delete(f"/api/sessions/{session}").status_code, 204)
        self.assertNotIn(session, self.rag.session_manager.sessions)

        self.ask(reply(text("x")), session_id=session)
        self.assertNotIn("first answer", self.requests[0]["system"])
        self.ask(reply(text("x")), session_id=other)
        self.assertIn("other answer", self.requests[0]["system"])

    def test_app_starts_and_lists_no_courses_if_the_catalog_is_unreadable(self):
        import app
        store = self.rag.vector_store
        broken = Mock(wraps=store.course_catalog)
        broken.get.side_effect = RuntimeError("database is locked at /secret/path")
        chunk_count = store.course_content.count()
        with patch.object(store, "course_catalog", broken), redirect_stdout(io.StringIO()) as log:
            asyncio.run(app.startup_event())
            response = self.api.get("/api/courses")
        self.assertEqual((response.status_code, response.json()), (200, {"total_courses": 0, "course_titles": []}))
        self.assertIn("/secret/path", log.getvalue())
        self.assertIn("Loaded 0 courses", log.getvalue())
        self.assertEqual(store.course_content.count(), chunk_count)

    def test_failed_query_does_not_leak_sources(self):
        failed = self.ask(tool_calls(outline(MCP)), RuntimeError("second call failed"))
        self.assertEqual(failed.status_code, 500)
        # Cites the same course without retrieving it, so only a leak could supply the source
        self.assertEqual(self.sources(tool_calls(outline("missing")), reply(text("x", *lesson_titles(MCP)))), [])

    # API errors

    def ask_with_api_error(self, message):
        """Send a question through the real SDK with a faked 400 reply; returns (detail, log, API requests)"""
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(400, json={
                "type": "error", "error": {"type": "invalid_request_error", "message": message}})

        with httpx.Client(transport=httpx.MockTransport(respond)) as http_client, \
             redirect_stdout(io.StringIO()) as log:
            self.rag.ai_generator.client = anthropic.Anthropic(api_key="fake-key", http_client=http_client)
            response = self.api.post("/api/query", json={"query": "question"})
        self.assertEqual(response.status_code, 500)
        return response.json()["detail"], log.getvalue(), len(requests)

    def test_usage_limit_has_a_clear_message_and_is_not_retried(self):
        detail, log, requests = self.ask_with_api_error(
            "You have reached your specified API usage limits. You will regain access on 2027-01-01 at 00:00 UTC.")
        self.assertEqual(detail, "The AI service has reached its usage limit. Please contact the administrator.")
        self.assertIn("2027-01-01", log)  # the details stay in the server log
        self.assertNotIn("fake-key", log)
        self.assertEqual(requests, 1)

    def test_other_bad_requests_keep_the_general_message(self):
        detail, _, _ = self.ask_with_api_error("messages: at least one message is required")
        self.assertEqual(detail, "The AI service could not process the request. Please try again later.")


if __name__ == "__main__":
    unittest.main()
