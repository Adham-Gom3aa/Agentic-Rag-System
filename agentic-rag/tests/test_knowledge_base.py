"""Tests for rag/knowledge_base.py (M4).  Run:  python -m pytest tests/test_knowledge_base.py -q
Uses a fake embedder, so no model download is needed."""

import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.contracts import IndexStatus, RetrievalSettings
from rag.knowledge_base import KnowledgeBase
from rag.vector_store import VectorStore

DOCUMENTS_FOLDER = Path(__file__).resolve().parent.parent / "data" / "documents"


class FakeEmbeddingStore(VectorStore):
    def embed_texts(self, texts):
        rows = []
        for text in texts:
            rows.append([len(text) % 7 + 1.0, text.count("a") + 0.0, 1.0])
        return np.array(rows, dtype=np.float32)


def make_knowledge_base(tmp_path, settings=None):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    for name in ["UNO.pdf", "yahtzee.pdf"]:
        shutil.copy(DOCUMENTS_FOLDER / name, documents_dir / name)
    current_settings = settings or RetrievalSettings()
    store = FakeEmbeddingStore(index_dir=tmp_path / "index")
    knowledge_base = KnowledgeBase(get_settings=lambda: current_settings, store=store, documents_dir=documents_dir)
    return knowledge_base, documents_dir


def test_ensure_index_builds_from_folder(tmp_path):
    knowledge_base, _ = make_knowledge_base(tmp_path)
    knowledge_base.ensure_index()
    stats = knowledge_base.index_stats()
    assert stats.num_documents == 2
    assert stats.num_chunks > 0
    assert not stats.needs_rebuild


def test_upload_txt_then_remove(tmp_path):
    knowledge_base, documents_dir = make_knowledge_base(tmp_path)
    knowledge_base.ensure_index()
    text_file = tmp_path / "mygame.txt"
    text_file.write_text("Roll the dice. The highest roll wins the round. " * 30)

    result = knowledge_base.upload_document(text_file)
    assert result.ok
    assert result.doc.num_pages is None
    assert (documents_dir / "mygame.txt").exists()

    assert knowledge_base.remove_document(result.doc.doc_id)
    assert not (documents_dir / "mygame.txt").exists()
    assert knowledge_base.store.count_chunks_of_document(result.doc.doc_id) == 0


def test_bad_uploads_are_reported(tmp_path):
    knowledge_base, _ = make_knowledge_base(tmp_path)
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("")
    wrong_type = tmp_path / "notes.docx"
    wrong_type.write_text("hello")

    assert knowledge_base.upload_document(empty_file).error == "empty file"
    assert "unsupported" in knowledge_base.upload_document(wrong_type).error
    failed = [info for info in knowledge_base.list_documents() if info.status == IndexStatus.FAILED]
    assert len(failed) == 2


def test_saved_index_is_reloaded(tmp_path):
    knowledge_base, documents_dir = make_knowledge_base(tmp_path)
    knowledge_base.ensure_index()
    store = FakeEmbeddingStore(index_dir=tmp_path / "index")
    reloaded = KnowledgeBase(get_settings=RetrievalSettings, store=store, documents_dir=documents_dir)
    assert reloaded.index_stats().num_chunks == knowledge_base.index_stats().num_chunks
    assert len(reloaded.list_documents()) == 2


def test_chunk_setting_change_needs_rebuild(tmp_path):
    settings = RetrievalSettings()
    knowledge_base, _ = make_knowledge_base(tmp_path, settings)
    knowledge_base.ensure_index()
    knowledge_base.get_settings = lambda: RetrievalSettings(chunk_size=400, chunk_overlap=50)
    assert knowledge_base.index_stats().needs_rebuild
    stats = knowledge_base.rebuild_index()
    assert stats.chunk_size == 400
    assert not stats.needs_rebuild


def test_remove_unknown_document_returns_false(tmp_path):
    knowledge_base, _ = make_knowledge_base(tmp_path)
    assert knowledge_base.remove_document("does_not_exist") is False
