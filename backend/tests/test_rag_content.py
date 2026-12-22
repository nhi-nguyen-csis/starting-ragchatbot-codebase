"""
Tests for how RAGSystem answers questions about course content, end to end.

Run from backend/:  uv run python -m unittest tests.test_rag_content
No network or API key is needed: Claude is faked, embeddings are a stub, and ChromaDB is temporary.
"""
import dataclasses
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from config import config
from rag_system import RAGSystem
from tests.test_search_tool import write_course_without_lessons
from tests.test_sources import (COMPUTER_USE, MCP, RETRIEVAL, StubEmbedding, lesson_link, reply, search,
                                text, tool_calls, write_course)


class RAGContentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = folder.name
        for title in (MCP, COMPUTER_USE, RETRIEVAL):
            write_course(folder.name, title)
        settings = dataclasses.replace(config, ANTHROPIC_API_KEY="fake-key",
                                       CHROMA_PATH=os.path.join(folder.name, "db"),
                                       OUTLINE_CACHE_PATH=os.path.join(folder.name, "outlines.json"))
        with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction", StubEmbedding):
            cls.rag = RAGSystem(settings)
        cls.rag.add_course_folder(folder.name)

    def ask(self, *responses, session_id=None, question="What is covered in lesson 1 of the MCP course?"):
        """Ask a question with Claude's responses scripted; returns (answer, sources)"""
        client = Mock()
        client.messages.create.side_effect = list(responses)
        self.rag.ai_generator.client = client
        self.create = client.messages.create
        return self.rag.query(question, session_id)

    def tool_result(self):
        """What the first tool call sent back to Claude"""
        return self.create.call_args_list[1].kwargs["messages"][-1]["content"][0]["content"]

    def test_content_question_is_answered_from_the_right_lesson(self):
        answer, sources = self.ask(tool_calls(search(course_name="MCP", lesson_number=1)),
                                   reply(text("Lesson 1 covers the transcript.", f"{MCP} - Lesson 1")))
        self.assertEqual(answer, "Lesson 1 covers the transcript.")
        self.assertEqual(sources, [{"text": f"{MCP} - Lesson 1", "link": lesson_link(MCP, 1)}])

        first_call = self.create.call_args_list[0].kwargs
        self.assertEqual(first_call["messages"][0]["content"],
                         "Answer this question about course materials: What is covered in lesson 1 of the MCP course?")
        results = self.tool_result()
        self.assertTrue(results)
        self.assertTrue(all(block["title"] == f"{MCP} - Lesson 1" for block in results))
        self.assertTrue(all("transcript of lesson 1" in block["content"][0]["text"] for block in results))

    def test_only_cited_lessons_are_sources_and_they_reset(self):
        _, sources = self.ask(tool_calls(search(course_name=RETRIEVAL)), reply(text("x", f"{RETRIEVAL} - Lesson 2")))
        self.assertEqual([s["text"] for s in sources], [f"{RETRIEVAL} - Lesson 2"])
        _, sources = self.ask(reply(text("4")), question="What is 2+2?")
        self.assertEqual(sources, [])

    def test_unknown_course_reaches_claude_as_text_and_has_no_sources(self):
        answer, sources = self.ask(tool_calls(search(course_name="Underwater Basket Weaving")),
                                   reply(text("That course doesn't exist.")))
        self.assertTrue(self.tool_result().startswith("No course found matching 'Underwater Basket Weaving'"))
        self.assertEqual((answer, sources), ("That course doesn't exist.", []))

    def test_history_is_used_and_trimmed(self):
        session = self.rag.session_manager.create_session()
        for number in (1, 2, 3):
            self.ask(reply(text(f"answer {number}")), session_id=session, question=f"question {number}")
        self.ask(reply(text("answer 4")), session_id=session, question="question 4")
        system = self.create.call_args.kwargs["system"]
        self.assertIn("User: question 3\nAssistant: answer 3", system)
        self.assertIn("User: question 2\nAssistant: answer 2", system)
        self.assertNotIn("question 1", system)  # MAX_HISTORY is 2 exchanges

    def test_document_without_lessons_can_be_searched(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        course, chunk_count = self.rag.add_course_document(write_course_without_lessons(folder.name, "Field Notes"))
        self.assertIsNotNone(course)
        self.assertGreater(chunk_count, 0)
        answer, _ = self.ask(tool_calls(search(query="vector quantization", course_name="Field Notes")),
                             reply(text("Quantization")), question="What do the field notes say?")
        self.assertIsInstance(self.tool_result(), list, self.tool_result())


if __name__ == "__main__":
    unittest.main()
