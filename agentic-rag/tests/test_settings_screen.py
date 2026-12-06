"""Tests for the Streamlit part of gui/settings.py. Skipped if Streamlit is not installed.
Run: python -m pytest -q"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest          # noqa: E402

from core.contracts import RetrievalSettings          # noqa: E402
from gui.settings import SettingsService               # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def screen(path, calls, root):
    """The script Streamlit runs in these tests (it runs in its own namespace)."""
    import sys
    sys.path.insert(0, root)
    from gui.settings import SettingsService, render
    render(SettingsService(path, rebuild_index=lambda: calls.append("rebuild")))


def open_screen(tmp_path):
    calls = []
    path = str(tmp_path / "settings.json")
    return AppTest.from_function(screen, args=(path, calls, ROOT)), path, calls


def field(app, name):
    return app.text_input(key=f"setting_{name}_0")


def test_screen_shows_all_fields_without_errors(tmp_path):
    app, _, _ = open_screen(tmp_path)
    app.run()
    assert not app.exception
    labels = [t.label for t in app.text_input] + [s.label for s in app.selectbox]
    for expected in ("Top-K", "Retrieval mode", "Chunk size (characters)", "Chunk overlap (characters)"):
        assert expected in labels
    assert [b.label for b in app.button] == ["Save settings", "Reset to defaults"]


def test_invalid_number_shows_error_and_saves_nothing(tmp_path):
    app, path, calls = open_screen(tmp_path)
    app.run()
    field(app, "top_k").set_value("abc")
    app.button[0].click().run()
    assert any("Top-K" in e.value for e in app.error)
    assert not os.path.exists(path) and calls == []


def test_overlap_larger_than_chunk_size_is_rejected(tmp_path):
    app, path, _ = open_screen(tmp_path)
    app.run()
    field(app, "chunk_size").set_value("500")
    field(app, "chunk_overlap").set_value("600")
    app.button[0].click().run()
    assert any("Overlap" in e.value for e in app.error)
    assert not os.path.exists(path)


def test_valid_change_is_saved_without_rebuild(tmp_path):
    app, path, calls = open_screen(tmp_path)
    app.run()
    field(app, "top_k").set_value("8")
    app.button[0].click().run()
    assert not app.error and any("top_k" in s.value for s in app.success)
    assert SettingsService(path).get_settings().top_k == 8
    assert calls == []


def test_chunk_change_rebuilds_the_index_and_says_so(tmp_path):
    app, path, calls = open_screen(tmp_path)
    app.run()
    field(app, "chunk_size").set_value("1000")
    app.button[0].click().run()
    assert calls == ["rebuild"]
    assert any("rebuilt" in i.value for i in app.info)
    assert SettingsService(path).get_settings().chunk_size == 1000


def test_saving_without_changes_does_nothing(tmp_path):
    app, path, calls = open_screen(tmp_path)
    app.run()
    app.button[0].click().run()
    assert any("Nothing changed" in i.value for i in app.info)
    assert not os.path.exists(path) and calls == []


def test_reset_restores_defaults(tmp_path):
    app, path, _ = open_screen(tmp_path)
    SettingsService(path).update_settings(RetrievalSettings(top_k=9))
    app.run()
    assert field(app, "top_k").value == "9"
    app.button[1].click().run()
    assert SettingsService(path).get_settings() == RetrievalSettings()
    assert app.text_input(key="setting_top_k_1").value == "5"
    assert any("reset" in s.value.lower() for s in app.success)
