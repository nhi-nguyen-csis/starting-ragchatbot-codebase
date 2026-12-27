"""
Tests for what happens when ChromaDB cannot be read: no false answers, no lost data, no crash.

Run from backend/:  uv run python -m unittest tests.test_database_errors
No network or API key is needed: Claude is faked, embeddings are a stub, and every test has its own temporary database.
"""
import dataclasses
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from config import config
from rag_system import RAGSystem
from search_tools import ToolError
from tests.test_sources import (COMPUTER_USE, MCP, RETRIEVAL, StubEmbedding, lesson_titles, outline, reply, search,
                                text, tool_calls, write_course)

DETAIL = "database is locked at /secret/path"


class DatabaseErrorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        for title in (MCP, RETRIEVAL):
            write_course(self.folder, title)
        self.cache_path = os.path.join(self.folder, "outlines.json")
        settings = dataclasses.replace(config, ANTHROPIC_API_KEY="fake-key", OUTLINE_CACHE_PATH=self.cache_path,
                                       CHROMA_PATH=os.path.join(self.folder, "db"))
        self.log = io.StringIO()
        output = redirect_stdout(self.log)
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction", StubEmbedding):
            self.rag = RAGSystem(settings)
        self.store = self.rag.vector_store
        self.assertEqual(self.rag.add_course_folder(self.folder)[0], 2)
        self.before = self.stored_data()

    def unreadable(self, collection):
        """Make reading a collection ("course_catalog" or "course_content") fail, while writing still works"""
        broken = Mock(wraps=getattr(self.store, collection))
        broken.get.side_effect = RuntimeError(DETAIL)
        return patch.object(self.store, collection, broken)

    def stored_data(self):
        """Everything stored about every course"""
        return [{key: collection.get()[key] for key in ("ids", "documents", "metadatas")}
                for collection in (self.store.course_catalog, self.store.course_content)]

    def parse(self, title):
        return self.rag.document_processor.process_course_document(
            os.path.join(self.folder, f"{title.split()[0].strip(':')}.txt"))

    def ask(self, *responses):
        """Ask a question with Claude's responses scripted; returns (answer, sources)"""
        self.rag.ai_generator.client = Mock()
        self.create = self.rag.ai_generator.client.messages.create
        self.create.side_effect = list(responses)
        return self.rag.query("question")

    # Tools

    def assert_safe_tool_error(self, call):
        name, args = call
        result = self.rag.tool_manager.execute_tool(name, **args)
        self.assertIsInstance(result, ToolError, result)
        self.assertNotIn("/secret/path", result)
        self.assertIn(f"Tool {name} failed: RuntimeError: {DETAIL}", self.log.getvalue())

    def test_unreadable_catalog_is_an_error_and_not_a_missing_course(self):
        for call in (search(course_name="MCP"), outline("MCP")):
            with self.subTest(call=call), self.unreadable("course_catalog"):
                self.assert_safe_tool_error(call)

    def test_catalog_that_fails_after_the_name_was_matched_is_an_error(self):
        # The outline tool reads the catalog a second time, for the lessons
        with patch.object(self.store, "_resolve_course_name", return_value=MCP), self.unreadable("course_catalog"):
            self.assert_safe_tool_error(outline("MCP"))

    def test_unreadable_transcripts_are_an_error_and_not_missing_ones(self):
        with self.unreadable("course_content"):
            self.assert_safe_tool_error(outline("MCP", include_summaries=True))

    def test_missing_course_is_still_not_an_error(self):
        name, args = search(course_name="Kubernetes")
        result = self.rag.tool_manager.execute_tool(name, **args)
        self.assertNotIsInstance(result, ToolError)
        self.assertIn("No course found matching 'Kubernetes'", result)

    def test_database_failure_ends_the_rounds_and_is_answered_safely(self):
        with self.unreadable("course_catalog"):
            answer, sources = self.ask(tool_calls(search(course_name="MCP")), reply(text("Could not be searched")))
        self.assertEqual((answer, sources), ("Could not be searched", []))
        self.assertEqual([call.kwargs["tool_choice"]["type"] for call in self.create.call_args_list], ["auto", "none"])
        self.assertTrue(self.create.call_args.kwargs["messages"][-1]["content"][0]["is_error"])
        self.assertNotIn("/secret/path", str(self.create.call_args_list))

    def test_missing_links_do_not_fail_a_search(self):
        with self.unreadable("course_catalog"):  # a search without a course name only needs the catalog for links
            _, sources = self.ask(tool_calls(search()), reply(text("Both", *lesson_titles(MCP), *lesson_titles(RETRIEVAL))))
        self.assertTrue(sources)
        self.assertEqual({source["link"] for source in sources}, {None})

    # Outline cache

    def test_unreadable_transcripts_leave_the_saved_outline_alone(self):
        request = tool_calls(outline(MCP, include_summaries=True, plain=True))
        self.ask(request, reply(text("Saved outline", *lesson_titles(MCP))))
        with open(self.cache_path) as file:
            saved = file.read()

        # The reply cites every lesson, so only the error keeps it from being saved
        with self.unreadable("course_content"):
            answer, _ = self.ask(request, reply(text("Bad outline", *lesson_titles(MCP))))
        self.assertEqual(answer, "Bad outline")
        with open(self.cache_path) as file:
            self.assertEqual(file.read(), saved)

        self.assertEqual(self.ask(request)[0], "Saved outline")  # reused once the database works again
        self.assertEqual(self.create.call_count, 1)

    # Callers that carry on without the course titles

    def test_course_list_and_general_questions_still_work(self):
        with self.unreadable("course_catalog"):
            self.assertEqual(self.store.get_existing_course_titles(), [])
            self.assertEqual(self.rag.get_course_analytics(), {"total_courses": 0, "course_titles": []})
            self.assertEqual(self.ask(reply(text("4"))), ("4", []))
        self.assertIn(DETAIL, self.log.getvalue())
        self.assertCountEqual(self.store.get_existing_course_titles(), [MCP, RETRIEVAL])

    # Stored data

    def test_adding_a_course_stops_before_writing_if_the_catalog_is_unreadable(self):
        course, chunks = self.parse(MCP)
        with self.unreadable("course_catalog"), patch.object(self.store, "course_content", Mock()) as content:
            catalog = self.store.course_catalog
            with self.assertRaisesRegex(RuntimeError, "database is locked"):
                self.store.add_course(course, chunks)
            catalog.add.assert_not_called()
            self.assertEqual(content.mock_calls, [])  # nothing added or deleted
        self.assertEqual(self.stored_data(), self.before)

    def test_unreadable_catalog_and_failed_write_do_not_delete_an_existing_course(self):
        with self.unreadable("course_catalog"), \
             patch.object(self.store, "add_course_metadata", side_effect=RuntimeError("write failed")):
            self.assertEqual(self.rag.add_course_folder(self.folder), (0, 0))
        self.assertEqual(self.stored_data(), self.before)

    def test_failed_write_does_not_change_an_existing_course(self):
        course, chunks = self.parse(MCP)
        for step in ("add_course_content", "add_course_metadata"):
            with self.subTest(step=step), patch.object(self.store, step, side_effect=RuntimeError("write failed")):
                with self.assertRaises(RuntimeError):
                    self.store.add_course(course, chunks)
                self.assertEqual(self.stored_data(), self.before)

    def test_new_course_is_added_on_the_next_start_after_a_failure(self):
        write_course(self.folder, COMPUTER_USE)
        with self.unreadable("course_catalog"):
            self.assertEqual(self.rag.add_course_folder(self.folder), (0, 0))
            self.assertEqual(self.rag.add_course_document(os.path.join(self.folder, "Building.txt")), (None, 0))
        self.assertEqual(self.stored_data(), self.before)

        self.assertEqual(self.rag.add_course_folder(self.folder)[0], 1)
        self.assertCountEqual(self.store.get_existing_course_titles(), [MCP, RETRIEVAL, COMPUTER_USE])


if __name__ == "__main__":
    unittest.main()
