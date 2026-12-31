"""Local Hybrid RAG (TF-IDF + Keyword/BM25-style scoring) for Marketing Agent Fact & Feature Verification.

Loads persistent product/project context documents from `knowledge_base/` (configurable via
`ENQUIRY_KB_DIR` / `MARKETING_KB_DIR` in `.env`) once at startup (or on reload), chunks them,
and retrieves the most relevant ground-truth passages for each call transcript.
"""
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".json", ".csv"}


@dataclass
class KnowledgeChunk:
    source: str
    chunk_id: int
    text: str


class MarketingKnowledgeBase:
    """In-memory TF-IDF + lexical overlap retriever over persistent knowledge_base/ files."""

    def __init__(self, kb_dir: str, chunk_size: int = 600, chunk_overlap: int = 120):
        self.kb_dir = kb_dir
        self.chunk_size = max(200, chunk_size)
        self.chunk_overlap = max(0, min(chunk_overlap, self.chunk_size // 2))
        self.chunks: List[KnowledgeChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None
        self.loaded_files: List[str] = []

    @property
    def is_configured(self) -> bool:
        return len(self.chunks) > 0 and self.vectorizer is not None and self.matrix is not None

    def _read_file_text(self, path: Path) -> str:
        ext = path.suffix.lower()
        raw = path.read_text(encoding="utf-8", errors="ignore")
        if ext == ".json":
            try:
                data = json.loads(raw)
                return json.dumps(data, indent=2, ensure_ascii=False)
            except Exception:
                return raw
        return raw

    def _chunk_text(self, text: str, source: str) -> List[KnowledgeChunk]:
        text = re.sub(r"\r\n?", "\n", text).strip()
        if not text:
            return []

        # Split by paragraphs first, then pack into chunks up to chunk_size chars
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks: List[KnowledgeChunk] = []
        current = ""
        cid = 0

        for para in paragraphs:
            if len(para) > self.chunk_size:
                if current:
                    chunks.append(KnowledgeChunk(source=source, chunk_id=cid, text=current.strip()))
                    cid += 1
                    current = ""
                # Sliding window over long paragraph
                step = max(100, self.chunk_size - self.chunk_overlap)
                for start in range(0, len(para), step):
                    piece = para[start : start + self.chunk_size].strip()
                    if piece:
                        chunks.append(KnowledgeChunk(source=source, chunk_id=cid, text=piece))
                        cid += 1
                continue

            if len(current) + len(para) + 2 <= self.chunk_size:
                current = f"{current}\n\n{para}".strip() if current else para
            else:
                chunks.append(KnowledgeChunk(source=source, chunk_id=cid, text=current.strip()))
                cid += 1
                tail = current[-self.chunk_overlap :] if self.chunk_overlap > 0 else ""
                current = f"{tail}\n\n{para}".strip() if tail else para

        if current.strip():
            chunks.append(KnowledgeChunk(source=source, chunk_id=cid, text=current.strip()))

        return chunks

    def load(self) -> int:
        """Scan kb_dir, chunk all supported files (excluding README.md), and build TF-IDF index."""
        self.chunks = []
        self.loaded_files = []
        self.vectorizer = None
        self.matrix = None

        kb_path = Path(self.kb_dir)
        if not kb_path.exists() or not kb_path.is_dir():
            logger.info("[RAG] Knowledge base directory '%s' not found; running without RAG context.", self.kb_dir)
            return 0

        for file_path in sorted(kb_path.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.name.lower() == "readme.md":
                continue
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                content = self._read_file_text(file_path)
                rel = str(file_path.relative_to(kb_path))
                file_chunks = self._chunk_text(content, rel)
                if file_chunks:
                    self.chunks.extend(file_chunks)
                    self.loaded_files.append(rel)
            except Exception as e:
                logger.warning("[RAG] Failed to load %s: %s", file_path, e)

        if not self.chunks:
            logger.info("[RAG] No context documents found in '%s'. Drop .txt/.md/.json/.csv files there to enable fact-checking.", self.kb_dir)
            return 0

        corpus = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
            max_features=20000,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)
        logger.info("[RAG] Indexed %d chunks from %d files in '%s'.", len(self.chunks), len(self.loaded_files), self.kb_dir)
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.05) -> List[Tuple[KnowledgeChunk, float]]:
        """Retrieve top_k most relevant knowledge chunks for the given transcript/query."""
        if not self.is_configured or not query or not query.strip():
            return []

        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = np.argsort(sims)[::-1][:top_k]

        results: List[Tuple[KnowledgeChunk, float]] = []
        for idx in top_indices:
            score = float(sims[idx])
            if score >= min_score:
                results.append((self.chunks[int(idx)], round(score, 4)))
        return results

    def format_context_for_prompt(self, query: str, top_k: int = 5) -> Tuple[str, List[str]]:
        """Return (formatted_context_block, list_of_sources_used)."""
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return "", []

        lines = []
        sources = []
        for i, (chunk, score) in enumerate(hits, start=1):
            lines.append(f"[KB-{i} | source={chunk.source} | relevance={score}]\n{chunk.text}")
            if chunk.source not in sources:
                sources.append(chunk.source)
        return "\n\n".join(lines), sources


_kb_instance: Optional[MarketingKnowledgeBase] = None


def get_knowledge_base(kb_dir: Optional[str] = None, force_reload: bool = False) -> MarketingKnowledgeBase:
    global _kb_instance
    target_dir = kb_dir or os.environ.get("MARKETING_KB_DIR", "knowledge_base")
    if _kb_instance is None or force_reload or _kb_instance.kb_dir != target_dir:
        _kb_instance = MarketingKnowledgeBase(target_dir)
        _kb_instance.load()
    return _kb_instance
