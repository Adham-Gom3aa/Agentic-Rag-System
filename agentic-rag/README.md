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

## Run
```
pip install -r requirements.txt
python app.py
```
