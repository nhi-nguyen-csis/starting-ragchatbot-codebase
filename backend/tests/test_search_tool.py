"""
Tests for CourseSearchTool.execute, against a real ChromaDB in a temporary folder.

Run from backend/:  uv run python -m unittest tests.test_search_tool
No network or API key is needed: embeddings are a stub.
"""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from config import config
from document_processor import DocumentProcessor
from search_tools import CourseSearchTool, ToolError, ToolManager
from vector_store import SearchResults, VectorStore
from tests.test_sources import COMPUTER_USE, MCP, RETRIEVAL, StubEmbedding, lesson_link, write_course


def make_store(path):
    """A VectorStore that uses the stub embeddings instead of downloading a model"""
    with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction", StubEmbedding):
        return VectorStore(path, config.EMBEDDING_MODEL, config.MAX_RESULTS)


def write_course_without_lessons(folder, title):
    """A document with course details and text but no 'Lesson N:' lines"""
    path = os.path.join(folder, "notes.txt")
    with open(path, "w") as file:
        file.write(f"Course Title: {title}\nCourse Link: https://example.com/notes\nCourse Instructor: Someone\n\n"
                   + "These notes explain vector quantization in detail. " * 40)
    return path


class CourseSearchToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = folder.name
        for title in (MCP, COMPUTER_USE, RETRIEVAL):
            write_course(folder.name, title)
        cls.store = make_store(os.path.join(folder.name, "db"))
        processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        cls.chunks = {}
        for file_name in sorted(os.listdir(folder.name)):
            if file_name.endswith(".txt"):
                course, chunks = processor.process_course_document(os.path.join(folder.name, file_name))
                cls.store.add_course_metadata(course)
                cls.store.add_course_content(chunks)
                cls.chunks[course.title] = chunks

    def setUp(self):
        self.tool = CourseSearchTool(self.store)

    def search(self, **args):
        return self.tool.execute(query=args.pop("query", "transcript of the lesson"), **args)

    # Result format

    def test_results_are_citable_blocks_with_course_and_lesson(self):
        results = self.search(course_name=MCP, lesson_number=1)
        all_chunks = {chunk.content for chunk in self.chunks[MCP]}
        self.assertTrue(results)
        for block in results:
            self.assertEqual(block["type"], "search_result")
            self.assertEqual(block["title"], f"{MCP} - Lesson 1")
            self.assertEqual(block["source"], block["title"])
            self.assertEqual(block["citations"], {"enabled": True})
            self.assertIn(block["content"][0]["text"], all_chunks)

    # Filters and limits

    def test_course_and_lesson_filters(self):
        lesson = self.search(course_name=RETRIEVAL, lesson_number=2)
        self.assertEqual({block["title"] for block in lesson}, {f"{RETRIEVAL} - Lesson 2"})
        course = self.search(course_name=RETRIEVAL)
        self.assertTrue(all(block["title"].startswith(RETRIEVAL) for block in course))

    def test_results_are_limited_to_max_results(self):
        self.assertEqual(len(self.search()), config.MAX_RESULTS)
        self.assertEqual(len(self.search(course_name=MCP)), config.MAX_RESULTS)

    # Course names

    def test_partial_course_name_resolves(self):
        self.assertTrue(all(block["title"].startswith(MCP) for block in self.search(course_name="mcp")))

    def test_unknown_and_ambiguous_course_names_return_errors(self):
        self.assertTrue(self.search(course_name="Underwater Basket Weaving").startswith("No course found"))
        ambiguous = self.search(course_name="Anthropic")
        self.assertIn("matches more than one course", ambiguous)
        self.assertIn(MCP, ambiguous)
        self.assertIn(COMPUTER_USE, ambiguous)

    # Nothing found

    def test_nothing_found_names_course_and_lesson(self):
        self.assertEqual(self.search(course_name=MCP, lesson_number=9),
                         f"No relevant content found in course '{MCP}' in lesson 9.")

    def test_nothing_found_names_lesson_zero(self):
        store = Mock(search=Mock(return_value=SearchResults([], [], [])))
        message = CourseSearchTool(store).execute(query="q", course_name=MCP, lesson_number=0)
        self.assertEqual(message, f"No relevant content found in course '{MCP}' in lesson 0.")

    def test_lesson_number_sent_as_text_still_filters(self):
        for number in ("2", " 2 "):
            results = self.search(course_name=MCP, lesson_number=number)
            self.assertIsInstance(results, list, results)
            self.assertEqual({block["title"] for block in results}, {f"{MCP} - Lesson 2"})

    def test_lesson_zero_is_a_real_filter(self):
        self.assertEqual({block["title"] for block in self.search(course_name=MCP, lesson_number=0)},
                         {f"{MCP} - Lesson 0"})

    def test_invalid_lesson_numbers_are_rejected(self):
        for number in ("two", "1.5", 1.5, True):
            with self.subTest(number=number):
                self.assertEqual(self.search(course_name=MCP, lesson_number=number),
                                 f"Invalid lesson number '{number}'. Lesson numbers are whole numbers, such as 1.")

    # Database problems

    def test_database_failure_becomes_an_error_without_details(self):
        manager = ToolManager()
        manager.register_tool(self.tool)
        failure = RuntimeError("no such table at /secret/path")
        with patch.object(self.store, "course_content", Mock(query=Mock(side_effect=failure))), \
             redirect_stdout(io.StringIO()) as log:
            result = manager.execute_tool("search_course_content", query="topic", course_name=MCP)
        self.assertIsInstance(result, ToolError)
        self.assertNotIn("/secret/path", result)
        self.assertIn("/secret/path", log.getvalue())  # the details stay in the server log

    # Sources

    def test_sources_list_each_lesson_once_with_its_link(self):
        results = self.search(course_name=MCP)
        sources = self.tool.last_sources
        self.assertEqual(len(sources), len({block["title"] for block in results}))
        for source in sources:
            number = int(source["text"].rsplit(" ", 1)[1])
            self.assertEqual(source, {"text": f"{MCP} - Lesson {number}", "link": lesson_link(MCP, number)})


class IngestionTests(unittest.TestCase):
    """What search can find depends on how documents are chunked and stored"""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)

    def test_every_chunk_says_which_course_and_lesson_it_is_from(self):
        write_course(self.folder, MCP)
        course, chunks = self.processor.process_course_document(os.path.join(self.folder, "MCP.txt"))
        self.assertGreater(len(chunks), len(course.lessons))  # several chunks per lesson
        for chunk in chunks:
            with self.subTest(lesson=chunk.lesson_number, chunk=chunk.chunk_index):
                self.assertTrue(chunk.content.startswith(f"Course {MCP} Lesson {chunk.lesson_number} content:"),
                                chunk.content[:60])

    def test_document_without_lessons_is_searchable(self):
        path = write_course_without_lessons(self.folder, "Field Notes")
        course, chunks = self.processor.process_course_document(path)
        self.assertTrue(all(chunk.content.startswith("Course Field Notes content:") for chunk in chunks))
        store = make_store(os.path.join(self.folder, "db"))
        store.add_course(course, chunks)
        tool = CourseSearchTool(store)
        results = tool.execute(query="vector quantization", course_name="Field Notes")
        self.assertIsInstance(results, list, results)
        self.assertIn("vector quantization", results[0]["content"][0]["text"])
        self.assertEqual(results[0]["title"], "Field Notes")
        self.assertEqual(tool.last_sources, [{"text": "Field Notes", "link": "https://example.com/notes"}])

    def test_missing_course_details_do_not_block_ingestion(self):
        path = os.path.join(self.folder, "bare.txt")
        with open(path, "w") as file:
            file.write("Course Title: Bare Course\n\nLesson 0: Start\n" + "Plain words about tokenizers. " * 30)
        course, chunks = self.processor.process_course_document(path)
        self.assertIsNone(course.instructor)
        store = make_store(os.path.join(self.folder, "db"))
        store.add_course(course, chunks)
        self.assertEqual(store.get_existing_course_titles(), ["Bare Course"])
        self.assertIsNone(store.get_course_link("Bare Course"))

    def test_failed_ingestion_leaves_nothing_behind(self):
        write_course(self.folder, MCP)
        course, chunks = self.processor.process_course_document(os.path.join(self.folder, "MCP.txt"))
        store = make_store(os.path.join(self.folder, "db"))
        with patch.object(store, "add_course_metadata", side_effect=RuntimeError("catalog unavailable")), \
             self.assertRaises(RuntimeError):
            store.add_course(course, chunks)
        self.assertEqual(store.get_existing_course_titles(), [])
        self.assertEqual(store.course_content.count(), 0)

        store.add_course(course, chunks)  # a later attempt adds the whole course
        self.assertEqual(store.get_existing_course_titles(), [MCP])
        self.assertEqual(store.course_content.count(), len(chunks))


if __name__ == "__main__":
    unittest.main()
