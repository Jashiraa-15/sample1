# Ask a PDF — a small RAG pipeline

Upload a PDF, index it, ask questions about it, and see which pages the answer came from.
The repository ships with the ReAct paper (`data/React_Paper.pdf`) so you have something to
ask questions about immediately.

## How it works

```
PDF  →  loader.py    reads each page into text
     →  chunker.py   cuts the text into overlapping pieces
     →  embedder.py  turns each piece into a vector
     →  store.py     keeps the vectors and finds the closest ones
     →  retriever.py takes a question and returns the best pieces
     →  generator.py sends those pieces plus the question to an LLM
     →  pipeline.py  runs the whole chain
     →  app.py       the Streamlit screen the user actually sees
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
streamlit run app.py
```

Nothing needs configuring. Out of the box there are no model downloads, no API key,
and no network calls — indexing the bundled ReAct paper takes about two seconds.

**Two switches in `.env`, both optional:**

- `EMBEDDER=tfidf` (default) uses simple keyword-weighted matching. Instant, offline.
  Set `EMBEDDER=openai` for real semantic search — one line in `src/embedder.py`
  already handles it. Worth mentioning on stage: the swap is one setting, which is
  the point of keeping the pieces separate.
- `OPENAI_API_KEY` blank (default) means the app shows you the retrieved passages
  instead of a written answer. Fill it in to get a real generated answer.

Deliberately no LangChain and no vector database. Every step is visible Python, which
is what makes it a good subject for Copilot to explain, fix and optimise.

## Running the tests

```bash
pytest
```

## Deliberate rough edges

This project is a teaching prop. Four things in it are left imperfect on purpose so that
GitHub Copilot has real work to do during a live session:

| Where | What is wrong | Command that fixes it |
|---|---|---|
| `src/store.py` | Cosine similarity is computed with nested Python loops instead of matrix maths | `/optimize` |
| `src/chunker.py` | Chunks are built by repeated string concatenation, one word at a time | `/optimize` |
| `src/loader.py` | No docstrings anywhere | `/doc` |
| `src/retriever.py` | Asking a question before indexing a PDF returns a blank answer instead of a clear message | `/fix` |
| `tests/` | Only one thin test exists | `/tests` |

Do not fix these before the session. They are the demo.

## A number worth showing live

Before you run `/optimize` on `src/store.py`, time a query so the room sees a real
figure — on 166 chunks it takes roughly 0.27 seconds, which is absurd for what it does.
Time it again after Copilot's rewrite. A measured before-and-after is far more convincing
than "this looks faster".

```python
import time
from src.pipeline import RAGPipeline
p = RAGPipeline(); p.ingest_pdf("data/React_Paper.pdf")
t = time.time(); p.ask("What is ReAct?"); print(f"{time.time()-t:.3f}s")
```
