"""
gui/knowledge_base.py  -  Owner: M4
Screen 1 - Knowledge Base.

Shows what the referee has read and lets the user change it:
  - counts: documents, chunks, embedding model, chunk settings
  - upload a PDF or TXT rulebook
  - document list with status (indexed / failed), pages, chunks and error text
  - remove a document (also removes its chunks)
  - rebuild the whole index

Backend functions used (all in AppBackend):
  upload_document(path), list_documents(), remove_document(doc_id),
  rebuild_index(), index_stats()
"""

from __future__ import annotations

import html
import tempfile
import time
from pathlib import Path

import streamlit as st

from core.contracts import DocumentInfo, IndexStatus
from gui.style import chip, section

UPLOAD_TYPES = ["pdf", "txt"]
FLASH_KEY = "kb_flash"
UPLOADER_COUNTER_KEY = "kb_uploader_counter"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _set_flash(kind: str, text: str) -> None:
    st.session_state[FLASH_KEY] = (kind, text)


def _show_flash() -> None:
    flash = st.session_state.pop(FLASH_KEY, None)
    if flash is None:
        return
    kind, text = flash
    if kind == "ok":
        st.success(text)
    elif kind == "error":
        st.error(text)
    else:
        st.info(text)


def _format_time(timestamp) -> str:
    if not timestamp:
        return "never"
    return time.strftime("%d %b %Y, %H:%M", time.localtime(timestamp))


def _save_to_temp_folder(uploaded_file) -> str:
    """Write the uploaded bytes to disk, keeping the original file name."""
    temp_folder = Path(tempfile.mkdtemp(prefix="referee_upload_"))
    safe_name = Path(uploaded_file.name).name
    temp_path = temp_folder / safe_name
    temp_path.write_bytes(uploaded_file.getvalue())
    return str(temp_path)


def _status_chip(info: DocumentInfo) -> str:
    if info.status == IndexStatus.INDEXED:
        return chip("indexed", "ok")
    if info.status == IndexStatus.FAILED:
        return chip("failed", "err")
    return chip("pending", "muted")


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _render_counts(backend) -> None:
    stats = backend.index_stats()
    documents = backend.list_documents()

    failed_count = 0
    for info in documents:
        if info.status == IndexStatus.FAILED:
            failed_count += 1

    first_row = st.columns(4)
    first_row[0].metric("Rulebooks indexed", stats.num_documents)
    first_row[1].metric("Chunks", stats.num_chunks)
    first_row[2].metric("Failed files", failed_count)
    first_row[3].metric("Last built", _format_time(stats.last_built_at))

    model_text = str(stats.embedding_model)
    chunk_text = f"chunks of {stats.chunk_size} characters, {stats.chunk_overlap} overlap"
    st.markdown(chip(f"model: {model_text}", "muted") + chip(chunk_text, "muted"),
                unsafe_allow_html=True)

    if stats.needs_rebuild:
        st.warning("The chunk settings changed since the index was built. "
                   "Press **Rebuild index** so the saved chunks match the new settings.")


def _render_upload(backend) -> None:
    section("Add a rulebook")
    uploader_counter = st.session_state.get(UPLOADER_COUNTER_KEY, 0)
    uploaded_files = st.file_uploader(
        "PDF or TXT rulebook",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        key=f"kb_uploader_{uploader_counter}",
        label_visibility="collapsed",
    )
    if not uploaded_files:
        return

    if not st.button("Add to knowledge base", type="primary", key="kb_add_button"):
        return

    ok_names = []
    error_messages = []
    with st.spinner("Reading and indexing..."):
        for uploaded_file in uploaded_files:
            temp_path = _save_to_temp_folder(uploaded_file)
            try:
                result = backend.upload_document(temp_path)
            except Exception as error:  # noqa: BLE001 - show it instead of crashing the screen
                error_messages.append(f"{uploaded_file.name}: {type(error).__name__}: {error}")
                continue
            if result.ok:
                ok_names.append(uploaded_file.name)
            else:
                error_messages.append(f"{uploaded_file.name}: {result.error}")

    if error_messages:
        _set_flash("error", "Could not add: " + " | ".join(error_messages))
    if ok_names and not error_messages:
        _set_flash("ok", "Added: " + ", ".join(ok_names))
    if ok_names and error_messages:
        st.session_state[FLASH_KEY] = ("error", "Added " + ", ".join(ok_names)
                                       + ". Could not add: " + " | ".join(error_messages))

    st.session_state[UPLOADER_COUNTER_KEY] = uploader_counter + 1
    st.rerun()


def _render_one_document(backend, info: DocumentInfo) -> None:
    with st.container(border=True):
        name_column, pages_column, chunks_column, remove_column = st.columns([5, 1.2, 1.2, 1.4])

        name_html = f"<b>{html.escape(info.doc_name)}</b><br>" + _status_chip(info)
        name_html += chip(info.file_type.upper(), "muted")
        name_column.markdown(name_html, unsafe_allow_html=True)

        pages_text = str(info.num_pages) if info.num_pages else "-"
        pages_column.metric("Pages", pages_text)
        chunks_column.metric("Chunks", info.num_chunks)

        if remove_column.button("Remove", key=f"kb_remove_{info.doc_id}"):
            removed = backend.remove_document(info.doc_id)
            if removed:
                _set_flash("ok", f"Removed {info.doc_name}.")
            else:
                _set_flash("error", f"Could not remove {info.doc_name}.")
            st.rerun()

        if info.status == IndexStatus.FAILED:
            error_text = info.error or "unknown error"
            st.markdown(chip("error: " + error_text, "err"), unsafe_allow_html=True)


def _render_document_list(backend) -> None:
    documents = backend.list_documents()
    section(f"Rulebooks ({len(documents)})")
    if not documents:
        st.info("No rulebooks yet. Add a PDF or TXT above, or press **Rebuild index** "
                "to read everything in `data/documents`.")
        return

    for info in documents:
        _render_one_document(backend, info)


def _render_rebuild(backend) -> None:
    section("Index")
    left_column, right_column = st.columns([1, 3])
    pressed = left_column.button("Rebuild index", key="kb_rebuild_button")
    right_column.caption("Re-reads every file in data/documents and rebuilds all chunks "
                         "and embeddings. Takes a few seconds.")
    if not pressed:
        return

    with st.spinner("Rebuilding the index..."):
        try:
            stats = backend.rebuild_index()
        except Exception as error:  # noqa: BLE001
            _set_flash("error", f"Rebuild failed: {type(error).__name__}: {error}")
            st.rerun()
            return
    _set_flash("ok", f"Index rebuilt: {stats.num_documents} rulebooks, {stats.num_chunks} chunks.")
    st.rerun()


# ---------------------------------------------------------------------------
# Entry point used by app.py
# ---------------------------------------------------------------------------

def render(backend) -> None:
    startup_error = getattr(backend, "kb_error", None)
    if startup_error:
        st.error(f"The knowledge base could not be built at start-up: {startup_error}")

    _show_flash()

    try:
        _render_counts(backend)
    except RuntimeError as error:
        st.error(str(error))
        return

    _render_upload(backend)
    _render_rebuild(backend)
    _render_document_list(backend)