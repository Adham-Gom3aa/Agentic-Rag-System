# Agentic RAG System

KBAI final project. Team of 6.

## Structure
- `agents/` one file per agent
- `core/` shared pieces (contracts, state, LLM client, tools, memory)
- `rag/` documents -> searchable index
- `gui/` one file per screen
- `eval/` evaluation + test questions
- `data/documents/` the 20+ source files; `data/index/` is auto-generated
- `tests/` `test_<module>.py`, each owner writes their own
- `report/` final report + slides

## Rules
- Every agent inherits `BaseAgent` and exposes `run(state) -> result`.
- Shared data shapes live in `core/contracts.py`. Change only with team agreement.
- Only edit files you own. One branch per person; merge to `main` through M1.
- Not allowed: LangChain, LangGraph, CrewAI, AutoGen, LlamaIndex.

## Getting started (everyone)
1. Clone the repo, then `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill in the LLM settings (or set `LLM_PROVIDER=fake`).
3. Put the rulebooks in `data/documents/` (shared via Google Drive, not GitHub - they are copyrighted).
4. Check the foundation works: `python -m pytest -q`

## Ready to use (don't rewrite these)
- `core/contracts.py` - every shared data shape
- `agents/base_agent.py` - inherit `BaseAgent`, write `_run(state) -> (output, summary)`
- `core/llm.py` - `self.llm.complete(...)` and `self.llm.complete_json(..., schema=...)`; `FakeLLM` for tests
- `core/tools.py` - tool registry with parameter validation
- `core/state.py` - `new_state`, `record_event`, `apply_result`, `limits_reached` (Supervisor)
- `core/fakes.py` - sample chunks, sample state and a fake search tool, so nobody waits for anyone
- `config.py` - paths and settings

## Run
```
pip install -r requirements.txt
python app.py
```
