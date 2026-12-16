"""tests/test_backend_eval.py  -  Owner: M5"""

from __future__ import annotations

from types import SimpleNamespace

from core.contracts import EvalMode
from eval.backend_eval import build_runners, get_chunk_fn


def test_build_runners_has_all_three_modes():
    backend = SimpleNamespace(supervisor=SimpleNamespace(agents={}), tools=None,
                              get_settings=lambda: None)
    assert set(build_runners(backend)) == set(EvalMode)


def test_get_chunk_fn_without_backend_support_returns_none():
    assert get_chunk_fn(SimpleNamespace())("any_id") is None


def test_get_chunk_fn_swallows_errors():
    def boom(_):
        raise RuntimeError("index down")

    assert get_chunk_fn(SimpleNamespace(get_chunk=boom))("x") is None