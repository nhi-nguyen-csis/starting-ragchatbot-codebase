# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Always use uv to run the server, do not use pip directly.
Make sure to use uv to manage all dependencies.
Use uv to run all Python files.

Requires Python 3.13+ and uv. `ANTHROPIC_API_KEY` must be set in a `.env` file in the repo root (template: `.env.example`).

```bash
uv sync          # install dependencies
./run.sh         # start the app with auto-reload on http://localhost:8000 (API docs at /docs)

# manual equivalent; must run from backend/ because paths are relative
# (../docs, ../frontend, ./chroma_db) and modules import each other by bare name
cd backend && uv run uvicorn app:app --reload --port 8000
```

There is no test suite, linter or frontend build step configured.

Check a query end to end (this makes real Anthropic API calls):

```bash
curl -s -X POST localhost:8000/api/query -H 'Content-Type: application/json' \
  -d '{"query":"What was covered in lesson 5 of the MCP course?"}'
```

If startup fails with a 401 from huggingface.co while downloading the embedding model, a stale saved Hugging Face token is the likely cause. Start with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1 ./run.sh`.

## Architecture

FastAPI serves both the JSON API and the static vanilla JS frontend. `RAGSystem` (`backend/rag_system.py`) wires all the components together. Retrieval is tool-based: Claude decides whether to search, and nothing is retrieved up front.

### Query flow

`script.js` → `POST /api/query` (`app.py`) → `RAGSystem.query` → `AIGenerator.generate_response`, which makes at most two Claude calls:

1. With tools available. If Claude answers directly (general knowledge), that is the final response.
2. If it requests tools, `ToolManager` runs them and the results go into a second call **without tools**. Claude therefore cannot search again, and may validly return an empty `content` list. Read replies through `_extract_text`, never `content[0].text`.

Conversation history is held in memory by `SessionManager` and added to the system prompt as text, not as prior messages. It is lost on every restart or reload.

### Two ChromaDB collections

- `course_catalog`: one entry per course, with the title as ID. Lessons are stored as a JSON string in the `lessons_json` metadata field. Used for resolving course names and by `get_course_outline`.
- `course_content`: transcript chunks, filtered by `course_title` and `lesson_number`. Used by `search_course_content`. It cannot answer outline questions.

`VectorStore._resolve_course_name` returns the *nearest* course for any input, including made-up names. Distances for valid short names overlap with those for unrelated names, so a similarity cutoff doesn't work; `CourseOutlineTool` instead tells Claude which course matched so it can reject a wrong one.

### Tools

To add a tool, subclass `Tool` in `search_tools.py` and register it in `RAGSystem.__init__`. The system prompt in `ai_generator.py` also guides when each tool is used. To show sources in the UI, set `self.last_sources` in the tool; `ToolManager.get_last_sources` returns only the first registered tool's non-empty list, and `RAGSystem.query` resets them after each query.

### Document ingestion

On startup, `app.py` loads `docs/`. Courses whose title is already in ChromaDB are skipped, so **edits to an existing document, or to chunking settings, have no effect until `backend/chroma_db/` is deleted** and rebuilt on the next start.

`DocumentProcessor` expects this format, and the course title is the unique identifier everywhere:

```
Course Title: ...
Course Link: ...
Course Instructor: ...

Lesson 0: Title
Lesson Link: ...
transcript text
```

`add_course_folder` also accepts `.pdf` and `.docx` names, but files are read as plain text, so only `.txt` really works.

## Things to know

- Settings (model, chunking, result and history limits) are in `backend/config.py`.
- `/api/query` errors go through `get_user_error_message` in `app.py`, which logs the details and returns a safe message that the frontend displays. Don't return raw exception text there.
- When changing `script.js`, bump its `?v=` number in `frontend/index.html`, or browsers may keep the cached version.
- `backend/ai_generator.py` uses CRLF line endings; the other source files use LF.
- `main.py` in the repo root is an unused placeholder.
