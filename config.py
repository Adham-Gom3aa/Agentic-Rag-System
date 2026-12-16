"""
config.py  -  Owner: M1

All settings in one place. Never hard-code paths, model names or limits in
other files: import them from here.

LLM settings come from a `.env` file (copy `.env.example` to `.env`).
Retrieval defaults live in core.contracts.RetrievalSettings.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"        # the rulebooks (PDF / TXT)
INDEX_DIR = DATA_DIR / "index"                # saved index (auto-generated)
SESSIONS_DIR = DATA_DIR / "sessions"          # saved chat sessions (optional)
EVAL_DIR = ROOT_DIR / "eval"
TEST_QUESTIONS_FILE = EVAL_DIR / "test_questions.json"
EVAL_RESULTS_DIR = EVAL_DIR / "results"
SETTINGS_FILE = DATA_DIR / "settings.json"    # saved RetrievalSettings

SUPPORTED_FILE_TYPES = (".pdf", ".txt")


# ---------------------------------------------------------------------------
# .env loader (no extra package needed)
# ---------------------------------------------------------------------------
def _load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines from .env into os.environ (existing vars win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(ROOT_DIR / ".env")


# ---------------------------------------------------------------------------
# LLM  - team model: Gemini 3.5 Flash-Lite via Gemini's OpenAI-compatible endpoint
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai_compatible")   # or "fake" for tests
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))   # 0 = repeatable answers
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))       # for network / rate-limit errors

# ---------------------------------------------------------------------------
# Embeddings  (M4 decides the model; change it here only)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
