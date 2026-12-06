"""Tests for gui/settings.py (the logic part). Run: python -m pytest -q"""

import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.contracts import FusionMethod, RetrievalMode, RetrievalSettings
from gui.settings import (FIELDS, SettingsService, changed_fields, chunking_changed,
                          parse_form)


# ---------- parse_form ----------

def test_valid_form_is_parsed():
    settings, errors = parse_form({"top_k": "8", "mode": "keyword", "chunk_size": "1000",
                                   "chunk_overlap": "100", "semantic_weight": "0.7"})
    assert errors == []
    assert settings.top_k == 8 and settings.mode == RetrievalMode.KEYWORD
    assert settings.chunk_size == 1000 and settings.chunk_overlap == 100
    assert settings.semantic_weight == 0.7


def test_numbers_from_widgets_are_accepted():
    settings, errors = parse_form({"top_k": 6.0, "chunk_size": 900, "semantic_weight": 1})
    assert errors == [] and settings.top_k == 6 and settings.semantic_weight == 1.0


def test_missing_fields_keep_current_values():
    current = RetrievalSettings(top_k=9)
    settings, errors = parse_form({"chunk_size": "700", "chunk_overlap": "50"}, current)
    assert errors == [] and settings.top_k == 9 and settings.chunk_size == 700


def test_text_instead_of_number():
    settings, errors = parse_form({"top_k": "abc"})
    assert settings is None and "Top-K" in errors[0]


def test_decimal_for_whole_number_field():
    settings, errors = parse_form({"top_k": "5.5"})
    assert settings is None and "whole number" in errors[0]


def test_empty_field():
    settings, errors = parse_form({"chunk_size": "  "})
    assert settings is None and "required" in errors[0]


def test_unknown_choice():
    settings, errors = parse_form({"mode": "magic"})
    assert settings is None and "semantic" in errors[0]


def test_choice_is_case_insensitive():
    settings, errors = parse_form({"mode": " Semantic ", "fusion": "RRF"})
    assert errors == [] and settings.mode == RetrievalMode.SEMANTIC
    assert settings.fusion == FusionMethod.RRF


def test_all_errors_are_reported_together():
    settings, errors = parse_form({"top_k": "x", "chunk_size": "y"})
    assert settings is None and len(errors) == 2


def test_shared_rules_are_applied():
    _, errors = parse_form({"top_k": "0"})
    assert any("Top-K" in e for e in errors)
    _, errors = parse_form({"chunk_size": "500", "chunk_overlap": "500"})
    assert any("Overlap" in e for e in errors)
    _, errors = parse_form({"top_k": "30", "candidate_k": "10"})
    assert any("Candidate" in e for e in errors)


def test_field_limits_match_the_contract():
    """The widget limits in FIELDS must agree with RetrievalSettings.validate()."""
    base = RetrievalSettings(chunk_overlap=0, candidate_k=200)   # so only the tested field matters
    for field_ in FIELDS:
        if field_.name not in ("top_k", "chunk_size"):
            continue
        lowest = replace(base, **{field_.name: int(field_.minimum)})
        highest = replace(base, **{field_.name: int(field_.maximum)})
        assert not lowest.validate(), field_.name
        assert not highest.validate(), field_.name
        assert replace(base, **{field_.name: int(field_.minimum) - 1}).validate(), field_.name
        assert replace(base, **{field_.name: int(field_.maximum) + 1}).validate(), field_.name


# ---------- helpers ----------

def test_chunking_changed_and_changed_fields():
    a = RetrievalSettings()
    assert not chunking_changed(a, replace(a, top_k=9))
    assert chunking_changed(a, replace(a, chunk_size=900))
    assert chunking_changed(a, replace(a, chunk_overlap=100))
    assert changed_fields(a, replace(a, top_k=9, mode=RetrievalMode.KEYWORD)) == ["top_k", "mode"]


# ---------- SettingsService ----------

def test_defaults_when_nothing_saved(tmp_path):
    assert SettingsService(tmp_path / "s.json").get_settings() == RetrievalSettings()


def test_save_and_reload(tmp_path):
    service = SettingsService(tmp_path / "data" / "s.json")      # folder is created
    new = RetrievalSettings(top_k=7, mode=RetrievalMode.SEMANTIC, fusion=FusionMethod.NORMALIZED_SUM)
    assert service.update_settings(new) == []
    reloaded = SettingsService(tmp_path / "data" / "s.json").get_settings()
    assert reloaded == new and reloaded.mode == RetrievalMode.SEMANTIC


def test_invalid_settings_are_not_saved(tmp_path):
    service = SettingsService(tmp_path / "s.json")
    errors = service.update_settings(RetrievalSettings(top_k=0))
    assert errors and not (tmp_path / "s.json").exists()


def test_damaged_file_falls_back_to_defaults(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{not json", encoding="utf-8")
    assert SettingsService(path).get_settings() == RetrievalSettings()
    path.write_text('{"top_k": 0}', encoding="utf-8")            # valid JSON, invalid values
    assert SettingsService(path).get_settings() == RetrievalSettings()


def test_rebuild_only_when_chunking_changes(tmp_path):
    calls = []
    service = SettingsService(tmp_path / "s.json", rebuild_index=lambda: calls.append(1))
    service.update_settings(RetrievalSettings(top_k=9))              # chunking unchanged
    assert calls == []
    service.update_settings(RetrievalSettings(top_k=9, chunk_size=900))
    assert calls == [1]
    service.update_settings(RetrievalSettings(top_k=3, chunk_size=900))   # only top_k changed
    assert calls == [1]


def test_rebuild_failure_is_reported_but_settings_stay_saved(tmp_path):
    def broken():
        raise RuntimeError("disk full")

    service = SettingsService(tmp_path / "s.json", rebuild_index=broken)
    errors = service.update_settings(RetrievalSettings(chunk_size=900))
    assert errors and "disk full" in errors[0]
    assert service.get_settings().chunk_size == 900


def test_works_without_rebuild_function(tmp_path):
    service = SettingsService(tmp_path / "s.json")
    assert service.update_settings(RetrievalSettings(chunk_size=900)) == []


def test_reset_to_defaults(tmp_path):
    service = SettingsService(tmp_path / "s.json")
    service.update_settings(RetrievalSettings(top_k=9))
    assert service.reset_to_defaults() == []
    assert service.get_settings() == RetrievalSettings()
