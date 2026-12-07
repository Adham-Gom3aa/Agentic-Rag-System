# Board Game Referee - Agentic RAG System

KBAI final project. Team of 6.

Ask a rules question about a board game and get a ruling with the rulebook page it came from.
The system reads 20 official rulebooks (PDF) and answers with 8 cooperating agents:
Router, Planner, Rewriter, Retriever, Reranker, Grader, Generator and Verifier,
coordinated only by a Supervisor.

## Structure
- `app.py` the Streamlit app (6 screens) and the backend the screens call
- `agents/` one file per agent, plus the Supervisor
- `core/` shared pieces (contracts, state, LLM client, tools, memory)
- `rag/` documents -> searchable index (ingest, vector store, search, knowledge base)
- `gui/` one file per screen
- `eval/` evaluation + test questions
- `data/documents/` the rulebooks (PDF / TXT); `data/index/` is auto-generated
- `tests/` `test_<module>.py`, each owner writes their own
- `report/` final report + slides
- `notebooks/` exploration of extraction, cleaning and chunking (M4)

## Rules
- Every agent inherits `BaseAgent` and exposes `run(state) -> result`.
- Shared data shapes live in `core/contracts.py`. Change only with team agreement.
- Only edit files you own. One branch per person; merge to `main` through M1.
- Not allowed: LangChain, LangGraph, CrewAI, AutoGen, LlamaIndex.
- Never commit `.env` or a real API key. Everyone uses their own Gemini key.

## Getting started (everyone)
1. Clone the repo and open the `agentic-rag` folder.
2. `pip install -r requirements.txt`
3. `python setup_project.py` asks for your Gemini API key and creates `.env` (no renaming needed).
   To work without a key, set `LLM_PROVIDER=fake` in `.env`.
4. The rulebooks are in `data/documents/`.
5. Check everything works: `python -m pytest -q`

## Run
```
python -m streamlit run app.py
```
The first start takes about a minute: it downloads the embedding model once, builds the
index from the rulebooks and loads the model. After that, the saved index in `data/index/`
is reused.

## The 6 screens
| Screen | What it does | Owner |
|---|---|---|
| Chat | Ask a question, get a cited ruling | M1 |
| Knowledge Base | Upload, list, remove rulebooks; rebuild the index | M4 |
| Sources | Rulebook excerpts behind the latest answer | M6 |
| Agent Activity | Step-by-step trace of the agents | M3 |
| Settings | Top-K, search mode, fusion, chunk size and more | M2 |
| Evaluation | Compares direct LLM, traditional RAG and agentic RAG | M5 |

## Ready to use (don't rewrite these)
- `core/contracts.py` - every shared data shape
- `agents/base_agent.py` - inherit `BaseAgent`, write `_run(state) -> (output, summary)`
- `core/llm.py` - `self.llm.complete(...)` and `self.llm.complete_json(..., schema=...)`; `FakeLLM` for tests
- `core/tools.py` - tool registry with parameter validation
- `core/state.py` - `new_state`, `record_event`, `apply_result`, `limits_reached` (Supervisor)
- `core/memory.py` - chat history per session (used by `app.py`)
- `core/fakes.py` - sample chunks, sample state and a fake search tool, so nobody waits for anyone
- `config.py` - paths and settings

## Tests
```
python -m pytest tests -q
```
`agents/demo_agents.py` is kept only so the tests can run without a real LLM or the other
members' agents. The app itself uses the real agents.