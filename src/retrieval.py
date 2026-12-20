"""LlamaIndex-powered hybrid retrieval (Vector + BM25) for job rubric documents."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, List

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src.schemas import RubricPassage


class DeterministicHashEmbedding(BaseEmbedding):
    """Lightweight local embedding using hashed token n-grams for zero-dependency indexing."""

    dim: int = 128

    @classmethod
    def class_name(cls) -> str:
        return "DeterministicHashEmbedding"

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = [t.strip(".,:;()[]{}\"'").lower() for t in text.split() if t.strip()]
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed(text)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._embed(text)


class RubricRetriever:
    """Indexes job rubrics with LlamaIndex and runs hybrid vector + BM25 retrieval."""

    def __init__(self) -> None:
        self._embed_model = DeterministicHashEmbedding()
        self._splitter = SentenceSplitter(chunk_size=256, chunk_overlap=32)
        self._indexes: Dict[str, VectorStoreIndex] = {}
        self._nodes_by_rubric: Dict[str, List[TextNode]] = {}

    def index_markdown_or_text(self, rubric_id: str, raw_text: str) -> int:
        """Split a rubric into section-tagged nodes and build a LlamaIndex store."""
        sections = self._split_sections(raw_text)
        docs = [
            Document(
                text=body,
                metadata={"rubric_id": rubric_id, "section": section},
            )
            for section, body in sections
        ]
        nodes = self._splitter.get_nodes_from_documents(docs)
        index = VectorStoreIndex(nodes, embed_model=self._embed_model)
        self._indexes[rubric_id] = index
        self._nodes_by_rubric[rubric_id] = nodes
        return len(nodes)

    def index_file(self, rubric_id: str, file_path: str | Path) -> int:
        """Load a .md, .txt, or .pdf rubric file and index it."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Rubric file not found: {path}")

        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            raw_text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            raw_text = path.read_text(encoding="utf-8")

        return self.index_markdown_or_text(rubric_id, raw_text)

    def retrieve(self, rubric_id: str, query: str, top_k: int = 4) -> List[RubricPassage]:
        """Run hybrid retrieval (vector similarity + BM25) and merge unique passages."""
        if rubric_id not in self._indexes:
            raise KeyError(f"Rubric '{rubric_id}' has not been indexed yet.")

        index = self._indexes[rubric_id]
        nodes = self._nodes_by_rubric[rubric_id]

        vec_retriever = index.as_retriever(similarity_top_k=top_k)
        vec_results = vec_retriever.retrieve(query)

        bm25_k = min(top_k, max(1, len(nodes)))
        bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=bm25_k)
        bm25_results = bm25_retriever.retrieve(query)

        merged: Dict[str, RubricPassage] = {}
        for item in list(vec_results) + list(bm25_results):
            node_id = item.node.node_id
            section = str(item.node.metadata.get("section", "General"))
            score = max(0.0, float(item.score or 0.0))
            if node_id not in merged or score > merged[node_id].score:
                merged[node_id] = RubricPassage(
                    rubric_id=rubric_id,
                    section=section,
                    text=item.node.get_content(),
                    score=round(score, 4),
                )

        ranked = sorted(merged.values(), key=lambda p: p.score, reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _split_sections(raw_text: str) -> List[tuple[str, str]]:
        """Group markdown headings so citations point to meaningful rubric sections."""
        sections: List[tuple[str, str]] = []
        current_title = "Overview"
        buffer: List[str] = []

        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                if buffer:
                    sections.append((current_title, "\n".join(buffer).strip()))
                    buffer = []
                current_title = stripped.lstrip("#").strip() or "Overview"
            else:
                buffer.append(line)

        if buffer:
            text = "\n".join(buffer).strip()
            if text:
                sections.append((current_title, text))

        return sections or [("Overview", raw_text.strip())]
