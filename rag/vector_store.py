"""
rag/vector_store.py  -  Owner: M4

Holds the chunks and their embeddings, saves / loads them in data/index/,
and can delete one document. No search here: see rag/search.py.

Files written to INDEX_DIR:
  vectors.npy  - one embedding row per chunk (same order as chunks.json)
  chunks.json  - the chunks (metadata + text)
  meta.json    - embedding model, chunk settings, build time
"""

import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np

import config
from core.contracts import Chunk

VECTORS_FILE_NAME = "vectors.npy"
CHUNKS_FILE_NAME = "chunks.json"
META_FILE_NAME = "meta.json"
EMBEDDING_BATCH_SIZE = 64
_MODEL_LOCK = threading.Lock()


class VectorStore:
    def __init__(self, index_dir=None, embedding_model_name=None):
        self.index_dir = Path(index_dir) if index_dir else Path(config.INDEX_DIR)
        self.embedding_model_name = embedding_model_name or config.EMBEDDING_MODEL
        self.chunks: List[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.chunk_size: Optional[int] = None
        self.chunk_overlap: Optional[int] = None
        self.last_built_at: Optional[float] = None
        self._model = None

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    def _load_model(self):
        if self._model is None:
            with _MODEL_LOCK:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.embedding_model_name)
        return self._model

    def embed_texts(self, texts):
        """Return a float32 array with one row per text."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._load_model()
        embeddings = model.encode(
            list(texts),
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query):
        """Return one embedding vector for a query."""
        return self.embed_texts([query])[0]

    # ------------------------------------------------------------------
    # Changing the index
    # ------------------------------------------------------------------
    def add_chunks(self, new_chunks):
        """Embed new chunks and append them. Returns how many were added."""
        if not new_chunks:
            return 0
        texts = []
        for chunk in new_chunks:
            texts.append(chunk.text)
        new_vectors = self.embed_texts(texts)

        if self.vectors.shape[0] == 0:
            self.vectors = new_vectors
        else:
            self.vectors = np.vstack([self.vectors, new_vectors])
        self.chunks.extend(new_chunks)
        self.last_built_at = time.time()
        return len(new_chunks)

    def remove_document(self, doc_id):
        """Delete every chunk (and vector) of one document. Returns chunks removed."""
        keep_positions = []
        for position, chunk in enumerate(self.chunks):
            if chunk.doc_id != doc_id:
                keep_positions.append(position)

        removed_count = len(self.chunks) - len(keep_positions)
        if removed_count == 0:
            return 0

        self.chunks = [self.chunks[position] for position in keep_positions]
        if keep_positions:
            self.vectors = self.vectors[keep_positions]
        else:
            self.vectors = np.zeros((0, 0), dtype=np.float32)
        return removed_count

    def clear(self):
        self.chunks = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.last_built_at = None

    def set_chunk_settings(self, chunk_size, chunk_overlap):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    def get_chunk(self, chunk_id):
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None

    def document_ids(self):
        seen_ids = []
        for chunk in self.chunks:
            if chunk.doc_id not in seen_ids:
                seen_ids.append(chunk.doc_id)
        return seen_ids

    def count_chunks_of_document(self, doc_id):
        count = 0
        for chunk in self.chunks:
            if chunk.doc_id == doc_id:
                count += 1
        return count

    def is_empty(self):
        return len(self.chunks) == 0

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------
    def save(self):
        self.index_dir.mkdir(parents=True, exist_ok=True)

        np.save(self.index_dir / VECTORS_FILE_NAME, self.vectors)

        chunk_rows = []
        for chunk in self.chunks:
            chunk_rows.append(asdict(chunk))
        chunks_path = self.index_dir / CHUNKS_FILE_NAME
        chunks_path.write_text(json.dumps(chunk_rows, ensure_ascii=False), encoding="utf-8")

        meta = {
            "embedding_model": self.embedding_model_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "last_built_at": self.last_built_at,
        }
        meta_path = self.index_dir / META_FILE_NAME
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def load(self):
        """Load the saved index. Returns True if it was loaded, False if missing or unusable."""
        vectors_path = self.index_dir / VECTORS_FILE_NAME
        chunks_path = self.index_dir / CHUNKS_FILE_NAME
        meta_path = self.index_dir / META_FILE_NAME
        if not (vectors_path.exists() and chunks_path.exists() and meta_path.exists()):
            return False

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            chunk_rows = json.loads(chunks_path.read_text(encoding="utf-8"))
            vectors = np.load(vectors_path)
            loaded_chunks = []
            for row in chunk_rows:
                loaded_chunks.append(Chunk(**row))
        except Exception:
            return False

        if vectors.shape[0] != len(loaded_chunks):
            return False
        if meta.get("embedding_model") != self.embedding_model_name:
            return False    # saved with another model: the vectors do not match

        self.chunks = loaded_chunks
        self.vectors = vectors.astype(np.float32)
        self.chunk_size = meta.get("chunk_size")
        self.chunk_overlap = meta.get("chunk_overlap")
        self.last_built_at = meta.get("last_built_at")
        return True
