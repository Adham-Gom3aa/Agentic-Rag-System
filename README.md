# Board Game Referee - Agentic RAG System

KBAI final project. Team of 6.

Ask a rules question about a board game and get a ruling with the rulebook page it came from.
The system reads 20 official rulebooks (PDF) and answers with 8 cooperating agents:
Router, Planner, Rewriter, Retriever, Reranker, Grader, Generator and Verifier,
coordinated by a Supervisor.

## Structure
- `app.py` — Streamlit app (6 screens) and the backend the screens call
- `agents/` — one file per agent (`router.py`, `planner.py`, `rewriter.py`, `retriever.py`, `reranker.py`, `grader.py`, `generator.py`, `verifier.py`) plus `supervisor.py` and `base_agent.py`
- `core/` — shared pieces (`contracts.py`, `state.py`, `llm.py`, `tools.py`, `memory.py`, `fakes.py`)
- `rag/` — documents → searchable index (`ingest.py`, `vector_store.py`, `search.py`, `knowledge_base.py`)
- `gui/` — one file per screen (`chat.py`, `knowledge_base.py`, `sources.py`, `activity.py`, `settings.py`, `evaluation.py`, `style.py`)
- `eval/` — evaluation logic (`run_eval.py`, `backend_eval.py`, `batch_eval.py`), `test_questions.json`, and `results/`
- `data/documents/` — 20 rulebooks (PDF); `data/index/` is auto-generated
- `tests/` — `test_<module>.py` for every agent and module
- `report/` — final report (`report.pdf`, `report.docx`)

## Rulebooks included
Catan, Clue (board + card), Jenga, Monopoly (+ Monopoly Deal), Phase 10, Risk, Scrabble,
Skip-Bo, Ticket to Ride, UNO (+ UNO Flip + house rules), Battleship, Connect 4,
Exploding Kittens, Chess (laws), Trivial Pursuit Family Edition, Yahtzee.

## Agent pipeline
```
Router ──► CLARIFY → stop, ask the user
       ──► GENERAL → Generator → Verifier
       ──► KNOWLEDGE → Planner → [Rewriter] → Retriever → Reranker → Grader
                        Grader insufficient → Rewriter → … (up to max_retrieval_rounds)
                        Grader sufficient  → Generator → Verifier
                        Verifier REVISE    → Generator again (up to max_revisions)
                        Verifier PASS      → done
```
Router and Planner run in parallel on the first step.

## Rules
- Every agent inherits `BaseAgent` and exposes `run(state) -> AgentResult`.
- Shared data shapes live in `core/contracts.py`. Change only with team agreement.
- Not allowed: LangChain, LangGraph, CrewAI, AutoGen, LlamaIndex.
- Never commit `.env` or a real API key. Everyone uses their own Gemini key.

## Getting started
1. Clone the repo.
2. `pip install -r requirements.txt`
3. `python setup_project.py` — asks for your Gemini API key and writes `.env`.
   To run without a real key: set `LLM_PROVIDER=fake` in `.env`.
4. Rulebooks are already in `data/documents/`.
5. Verify everything works: `python -m pytest -q`

## Run
```
python -m streamlit run app.py
```
The first start takes about a minute: it downloads the embedding model once, builds the
index from the rulebooks, and loads the model. After that, the saved index in `data/index/`
is reused automatically.

## The 6 screens
| Screen | What it does |
|---|---|
| Chat | Ask a question, get a cited ruling |
| Knowledge Base | Upload, list, remove rulebooks; rebuild the index |
| Sources | Rulebook excerpts behind the latest answer |
| Agent Activity | Step-by-step trace of the agents |
| Settings | Top-K, search mode, fusion, chunk size and more |
| Evaluation | Batch-runs test questions and compares direct LLM, traditional RAG and agentic RAG |

## LLM
Gemini Flash-Lite via Gemini's OpenAI-compatible endpoint (`gemini-3.5-flash-lite`).
Temperature is fixed at 0 for repeatable answers.
Set `LLM_PROVIDER=fake` in `.env` to run entirely offline (tests use this).

## Embeddings
`sentence-transformers/all-MiniLM-L6-v2` — downloaded once, then cached locally.
The embedding model is set in `config.py` (`EMBEDDING_MODEL`).

## Key shared modules (don't rewrite these)
| File | What it provides |
|---|---|
| `core/contracts.py` | Every shared data shape (`SharedState`, `AgentResult`, `ChatResponse`, …) |
| `agents/base_agent.py` | Inherit `BaseAgent`, implement `_run(state) -> (output, summary)` |
| `core/llm.py` | `self.llm.complete(...)` and `self.llm.complete_json(..., schema=...)`; `FakeLLM` for tests |
| `core/tools.py` | Tool registry with parameter validation |
| `core/state.py` | `new_state`, `record_event`, `apply_result`, `limits_reached` |
| `core/memory.py` | Per-session chat history (used by `app.py`) |
| `core/fakes.py` | Sample chunks, sample state, fake search tool — no real LLM needed |
| `config.py` | All paths, model names and limits in one place |

## Tests
```
python -m pytest tests -q
```
`agents/demo_agents.py` exists only so the test suite can run without a real LLM or
other members' agents. The app itself uses the real agents.
