"""
rag/knowledge_base.py  -  Owner: M4

Document management on top of the VectorStore. AppBackend delegates to this
class, so app.py (M1) only needs small one-line methods.

  upload_document(path) -> UploadResult
  list_documents()      -> list[DocumentInfo]
  remove_document(id)   -> bool          (also removes its chunks and its file)
  rebuild_index()       -> IndexStats    (re-reads every file in data/documents)
  index_stats()         -> IndexStats
  get_chunk(chunk_id)   -> Chunk | None
  ensure_index()        builds the index once if nothing is saved yet
"""

import json
import shutil
from pathlib import Path
from typing import Callable, List, Optional

import config
from core.contracts import (
    Chunk,
    DocumentInfo,
    IndexStats,
    IndexStatus,
    RetrievalSettings,
    UploadResult,
    from_dict,
    to_dict,
)
from rag.ingest import ingest_file
from rag.vector_store import VectorStore

DOCUMENTS_FILE_NAME = "documents.json"


class KnowledgeBase:
    def __init__(
        self,
        get_settings: Optional[Callable[[], RetrievalSettings]] = None,
        store: Optional[VectorStore] = None,
        documents_dir=None,
    ):
        self.get_settings = get_settings or RetrievalSettings
        self.store = store or VectorStore()
        self.documents_dir = Path(documents_dir) if documents_dir else Path(config.DOCUMENTS_DIR)
        self.documents = {}      # doc_id -> DocumentInfo
        self._load_saved()

    # ------------------------------------------------------------------
    # Saved state
    # ------------------------------------------------------------------
    def _registry_path(self):
        return self.store.index_dir / DOCUMENTS_FILE_NAME

    def _load_saved(self):
        if not self.store.load():
            return
        try:
            rows = json.loads(self._registry_path().read_text(encoding="utf-8"))
            for row in rows:
                info = from_dict(DocumentInfo, row)
                self.documents[info.doc_id] = info
        except Exception:
            self.documents = {}
            self.store.clear()

    def _save(self):
        self.store.index_dir.mkdir(parents=True, exist_ok=True)
        self.store.save()
        rows = []
        for info in self.documents.values():
            rows.append(to_dict(info))
        self._registry_path().write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ensure_index(self):
        """Build the index from data/documents if nothing is saved yet."""
        if self.store.is_empty():
            self.rebuild_index()

    def list_documents(self) -> List[DocumentInfo]:
        infos = list(self.documents.values())
        infos.sort(key=lambda info: info.doc_name.lower())
        return infos

    def get_chunk(self, chunk_id) -> Optional[Chunk]:
        return self.store.get_chunk(chunk_id)

    def upload_document(self, file_path) -> UploadResult:
        source_path = Path(file_path)
        suffix = source_path.suffix.lower()
        if suffix not in config.SUPPORTED_FILE_TYPES:
            return self._failed_upload(source_path, f"unsupported file type: {suffix or 'none'}")
        if not source_path.exists():
            return self._failed_upload(source_path, "file not found")
        if source_path.stat().st_size == 0:
            return self._failed_upload(source_path, "empty file")

        settings = self.get_settings()
        try:
            chunks, number_of_pages = ingest_file(source_path, settings.chunk_size, settings.chunk_overlap)
        except ValueError as error:
            return self._failed_upload(source_path, str(error))

        stored_path = self._copy_into_documents(source_path)
        doc_id = chunks[0].doc_id
        if doc_id in self.documents:
            self.store.remove_document(doc_id)      # same name uploaded again: replace it

        try:
            self.store.add_chunks(chunks)
        except Exception as error:
            return self._failed_upload(source_path, f"embedding failed ({type(error).__name__})")

        info = DocumentInfo(
            doc_id=doc_id,
            doc_name=stored_path.name,
            file_type=suffix.lstrip("."),
            path=str(stored_path),
            num_pages=number_of_pages,
            num_chunks=len(chunks),
            status=IndexStatus.INDEXED,
        )
        self.documents[doc_id] = info
        self.store.set_chunk_settings(settings.chunk_size, settings.chunk_overlap)
        self._save()
        return UploadResult(doc=info, ok=True)

    def remove_document(self, doc_id) -> bool:
        info = self.documents.pop(doc_id, None)
        removed_chunks = self.store.remove_document(doc_id)
        if info is None and removed_chunks == 0:
            return False
        if info is not None:
            self._delete_stored_file(info)
        self._save()
        return True

    def rebuild_index(self) -> IndexStats:
        settings = self.get_settings()
        self.store.clear()
        self.documents = {}

        for file_path in self._document_files():
            self._index_one_file(file_path, settings)

        self.store.set_chunk_settings(settings.chunk_size, settings.chunk_overlap)
        self._save()
        return self.index_stats()

    def index_stats(self) -> IndexStats:
        settings = self.get_settings()
        indexed_count = 0
        for info in self.documents.values():
            if info.status == IndexStatus.INDEXED:
                indexed_count += 1

        needs_rebuild = False
        if not self.store.is_empty():
            needs_rebuild = (self.store.chunk_size != settings.chunk_size
                             or self.store.chunk_overlap != settings.chunk_overlap)

        return IndexStats(
            num_documents=indexed_count,
            num_chunks=len(self.store.chunks),
            embedding_model=self.store.embedding_model_name,
            chunk_size=self.store.chunk_size or settings.chunk_size,
            chunk_overlap=self.store.chunk_overlap or settings.chunk_overlap,
            last_built_at=self.store.last_built_at,
            needs_rebuild=needs_rebuild,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _document_files(self):
        files = []
        if self.documents_dir.exists():
            for file_path in sorted(self.documents_dir.glob("*")):
                if file_path.suffix.lower() in config.SUPPORTED_FILE_TYPES:
                    files.append(file_path)
        return files

    def _index_one_file(self, file_path, settings):
        try:
            chunks, number_of_pages = ingest_file(file_path, settings.chunk_size, settings.chunk_overlap)
            self.store.add_chunks(chunks)
        except Exception as error:
            message = str(error) if isinstance(error, ValueError) else type(error).__name__
            doc_id = file_path.stem.lower()
            self.documents[doc_id] = DocumentInfo(
                doc_id=doc_id, doc_name=file_path.name, file_type=file_path.suffix.lstrip(".").lower(),
                path=str(file_path), status=IndexStatus.FAILED, error=message)
            return
        doc_id = chunks[0].doc_id
        self.documents[doc_id] = DocumentInfo(
            doc_id=doc_id,
            doc_name=file_path.name,
            file_type=file_path.suffix.lstrip(".").lower(),
            path=str(file_path),
            num_pages=number_of_pages,
            num_chunks=len(chunks),
            status=IndexStatus.INDEXED,
        )

    def _failed_upload(self, source_path, message) -> UploadResult:
        doc_id = "failed_" + source_path.stem.lower()
        info = DocumentInfo(
            doc_id=doc_id,
            doc_name=source_path.name,
            file_type=source_path.suffix.lstrip(".").lower(),
            path=str(source_path),
            status=IndexStatus.FAILED,
            error=message,
        )
        self.documents[doc_id] = info
        self._save()
        return UploadResult(doc=info, ok=False, error=message)

    def _copy_into_documents(self, source_path) -> Path:
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.documents_dir / source_path.name
        if source_path.resolve() != target_path.resolve():
            shutil.copyfile(source_path, target_path)
        return target_path

    def _delete_stored_file(self, info):
        stored_path = Path(info.path)
        try:
            inside_documents = self.documents_dir.resolve() in stored_path.resolve().parents
            if inside_documents and stored_path.exists():
                stored_path.unlink()
        except OSError:
            pass
