"""
gui/settings.py  -  Owner: M2   (Screen 5 - Retrieval Settings)

This file has two parts:

1. LOGIC (no GUI library needed, fully tested)
   - FIELDS         : the form fields (label, type, limits) the screen must show
   - parse_form()   : turns what the user typed into a valid RetrievalSettings,
                      or a list of readable error messages
   - SettingsService: get_settings() / update_settings() = the two functions
                      the Backend exposes to the GUI. Saves to config.SETTINGS_FILE
                      and asks M4 to rebuild the index when chunking changes.

2. SCREEN (Streamlit)
   render(backend) draws the screen. It loops over FIELDS, calls parse_form()
   and then backend.update_settings(). All rules stay in part 1, so changing
   the GUI library later only means rewriting render().

Wiring (done by M1 in the Backend):
    service = SettingsService(rebuild_index=indexer.rebuild_index)   # M4's function
    backend.get_settings    = service.get_settings
    backend.update_settings = service.update_settings

Use in app.py (M1):
    from gui.settings import render
    render(backend)        # backend only needs get_settings() and update_settings()
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

import config
from core.contracts import (FusionMethod, RetrievalMode, RetrievalSettings, from_dict, to_dict)

# ---------------------------------------------------------------------------
# 1a. The form fields
# ---------------------------------------------------------------------------


@dataclass
class FieldSpec:
    name: str                          # attribute of RetrievalSettings
    label: str                         # text shown next to the input
    kind: str                          # "int", "float" or "choice"
    help: str = ""
    minimum: Optional[float] = None    # widget hint (the real rules are in RetrievalSettings.validate)
    maximum: Optional[float] = None
    choices: list[str] = field(default_factory=list)   # for kind == "choice"
    needs_rebuild: bool = False        # True: changing it rebuilds the index


FIELDS: list[FieldSpec] = [
    FieldSpec("top_k", "Top-K", "int", "How many chunks are kept as evidence.", 1, 50),
    FieldSpec("mode", "Retrieval mode", "choice", "Semantic, keyword (BM25) or both fused.",
              choices=[m.value for m in RetrievalMode]),
    FieldSpec("chunk_size", "Chunk size (characters)", "int",
              "Size of each text chunk. Changing it rebuilds the index.", 100, 5000,
              needs_rebuild=True),
    FieldSpec("chunk_overlap", "Chunk overlap (characters)", "int",
              "Characters shared by neighbouring chunks. Must be smaller than the chunk size. "
              "Changing it rebuilds the index.", 0, 4999, needs_rebuild=True),
    FieldSpec("candidate_k", "Candidates before reranking", "int",
              "How many chunks are fetched before the Reranker keeps Top-K.", 1, 200),
    FieldSpec("fusion", "Hybrid fusion method", "choice",
              "How semantic and keyword scores are combined.",
              choices=[f.value for f in FusionMethod]),
    FieldSpec("semantic_weight", "Semantic weight", "float",
              "Only used by normalized_sum fusion (keyword weight = 1 - this).", 0.0, 1.0),
]

_FIELD_BY_NAME = {spec.name: spec for spec in FIELDS}


# ---------------------------------------------------------------------------
# 1b. Reading and checking what the user typed
# ---------------------------------------------------------------------------

def _parse_int(label: str, value: Any, errors: list[str]) -> Optional[int]:
    if isinstance(value, bool):
        errors.append(f"{label} must be a whole number.")
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value).strip()
    try:
        return int(text)
    except ValueError:
        errors.append(f"{label} must be a whole number (got {text!r}).")
        return None


def _parse_float(label: str, value: Any, errors: list[str]) -> Optional[float]:
    if isinstance(value, bool):
        errors.append(f"{label} must be a number.")
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    try:
        return float(text)
    except ValueError:
        errors.append(f"{label} must be a number (got {text!r}).")
        return None


def parse_form(raw: dict[str, Any], current: Optional[RetrievalSettings] = None
               ) -> tuple[Optional[RetrievalSettings], list[str]]:
    """Turn the form values into settings.

    raw     : {field name: value as typed}. Missing fields keep their current value.
    current : the settings now in use (defaults if not given).
    Returns (settings, []) when valid, or (None, [error messages]) when not.
    """
    current = current or RetrievalSettings()
    errors: list[str] = []
    values: dict[str, Any] = {}

    for spec in FIELDS:
        if spec.name not in raw:
            continue
        value = raw[spec.name]
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"{spec.label} is required.")
            continue
        if spec.kind == "int":
            parsed = _parse_int(spec.label, value, errors)
        elif spec.kind == "float":
            parsed = _parse_float(spec.label, value, errors)
        else:                                                   # choice
            text = str(value).strip().lower()
            if text not in spec.choices:
                errors.append(f"{spec.label} must be one of: {', '.join(spec.choices)}.")
                continue
            parsed = {"mode": RetrievalMode, "fusion": FusionMethod}[spec.name](text)
        if parsed is not None:
            values[spec.name] = parsed

    if errors:
        return None, errors

    new = replace(current, **values)
    errors = new.validate()                 # the shared rules from core/contracts.py
    return (None, errors) if errors else (new, [])


def chunking_changed(old: RetrievalSettings, new: RetrievalSettings) -> bool:
    """The index must be rebuilt only when the chunking changes."""
    return (old.chunk_size, old.chunk_overlap) != (new.chunk_size, new.chunk_overlap)


def changed_fields(old: RetrievalSettings, new: RetrievalSettings) -> list[str]:
    """Names of the fields that differ (useful for a 'saved' message)."""
    return [spec.name for spec in FIELDS if getattr(old, spec.name) != getattr(new, spec.name)]


# ---------------------------------------------------------------------------
# 1c. Saving, loading and rebuilding   (the Backend's two settings functions)
# ---------------------------------------------------------------------------

class SettingsService:
    def __init__(self, path: Path | str = config.SETTINGS_FILE,
                 rebuild_index: Optional[Callable[[], Any]] = None):
        self.path = Path(path)
        self._rebuild_index = rebuild_index      # M4's rebuild_index(); None until wired

    def get_settings(self) -> RetrievalSettings:
        """Saved settings, or the defaults if nothing is saved or the file is damaged."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            settings = from_dict(RetrievalSettings, data)
            if not settings.validate():
                return settings
        except (OSError, ValueError, TypeError):
            pass
        return RetrievalSettings()

    def update_settings(self, settings: RetrievalSettings) -> list[str]:
        """Validate, save and (if the chunking changed) rebuild the index.
        Returns a list of error messages; an empty list means success."""
        errors = settings.validate()
        if errors:
            return errors

        old = self.get_settings()
        try:
            self._save(settings)
        except OSError as exc:
            return [f"Could not save the settings: {exc}"]

        if chunking_changed(old, settings) and self._rebuild_index is not None:
            try:
                self._rebuild_index()
            except Exception as exc:  # noqa: BLE001 - show the problem on the screen
                return [f"Settings were saved, but rebuilding the index failed: {exc}. "
                        f"Use the Rebuild button on the Knowledge Base screen."]
        return []

    def reset_to_defaults(self) -> list[str]:
        return self.update_settings(RetrievalSettings())

    def _save(self, settings: RetrievalSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(to_dict(settings), indent=2), encoding="utf-8")
        os.replace(tmp, self.path)          # never leaves a half-written file


# ---------------------------------------------------------------------------
# 2. The Streamlit screen
# ---------------------------------------------------------------------------

def render(backend) -> None:
    """Screen 5 - Retrieval Settings.

    backend: any object with get_settings() -> RetrievalSettings and
             update_settings(RetrievalSettings) -> list[str] (error messages).
    """
    import streamlit as st          # imported here so the logic above works without Streamlit

    st.header("Retrieval Settings")

    flash = st.session_state.pop("settings_flash", None)
    if flash:
        st.success(flash)

    current = backend.get_settings()
    # A new version number makes Streamlit build fresh widgets, so "Reset" can show the defaults.
    version = st.session_state.get("settings_version", 0)

    st.caption(f"Active now: Top-K {current.top_k} | {current.mode.value} | "
               f"chunk size {current.chunk_size} | overlap {current.chunk_overlap}")

    with st.form("retrieval_settings"):
        raw: dict[str, str] = {}
        for spec in FIELDS:
            key = f"setting_{spec.name}_{version}"
            value = getattr(current, spec.name)
            if spec.kind == "choice":
                raw[spec.name] = st.selectbox(spec.label, spec.choices,
                                              index=spec.choices.index(value.value),
                                              help=spec.help, key=key)
            else:   # text boxes (not number boxes) so wrong input is caught and explained below
                raw[spec.name] = st.text_input(spec.label, value=str(value),
                                               help=spec.help, key=key)
        st.caption("Changing the chunk size or overlap rebuilds the index, which can take a moment.")
        save_col, reset_col = st.columns(2)
        save = save_col.form_submit_button("Save settings", type="primary")
        reset = reset_col.form_submit_button("Reset to defaults")

    if save:
        new, errors = parse_form(raw, current)
        if errors:
            for message in errors:
                st.error(message)
            return
        changed = changed_fields(current, new)
        if not changed:
            st.info("Nothing changed.")
            return
        with st.spinner("Saving..."):
            errors = backend.update_settings(new)
        if errors:
            for message in errors:
                st.error(message)
            return
        st.success("Settings saved: " + ", ".join(changed) + ".")
        if chunking_changed(current, new):
            st.info("Chunk size or overlap changed, so the index must be rebuilt to use them. "
                    "If it was not rebuilt automatically, press Rebuild on the Knowledge Base screen.")

    if reset:
        errors = backend.update_settings(RetrievalSettings())
        if errors:
            for message in errors:
                st.error(message)
            return
        st.session_state["settings_version"] = version + 1
        st.session_state["settings_flash"] = "Settings reset to the defaults."
        st.rerun()
