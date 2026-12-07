"""
eval/run_eval.py  -  Owner: M5

Evaluation: direct LLM vs traditional RAG vs agentic RAG.

Part 1: load_test_questions() reads eval/test_questions.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from core.contracts import TestQuestion, from_dict

QUESTIONS_FILE = Path(__file__).with_name("test_questions.json")


def load_test_questions(path: Optional[Path] = None) -> list[TestQuestion]:
    """Read the test questions file and return a list of TestQuestion objects.
    Raises ValueError with a clear message if the file is broken."""
    path = Path(path) if path else QUESTIONS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Test questions file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Test questions file is not valid JSON: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError("Test questions file must contain a list of questions")

    questions = []
    for i, item in enumerate(data):
        try:
            questions.append(from_dict(TestQuestion, item))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Question #{i + 1} is invalid: {exc}") from exc
    return questions