"""B2 — Hybrid RAG baseline (Code-Aware Okapi BM25 + Dense Vector RRF, no Graph)."""

from __future__ import annotations

import math
import re
from collections import Counter

from loguru import logger

from pygraph.config import get_settings
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.models import CodeChunk
from pygraph.retrieval.b1_vector_rag import VectorRetriever
from pygraph.retrieval.base import EvidenceChunk, RetrievalResult, assemble_evidence

_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize_code(text: str) -> list[str]:
    """Code-aware tokenizer preserving both full identifiers and CamelCase/snake_case sub-tokens."""
    if not text:
        return []
    tokens: list[str] = []
    for raw in _IDENT_RE.findall(text):
        low = raw.lower()
        tokens.append(low)
        # Split snake_case and CamelCase so queries match both exact symbols and concepts
        sub_parts: list[str] = []
        for piece in raw.split("_"):
            if not piece:
                continue
            for camel_piece in _CAMEL_SPLIT_RE.split(piece):
                if camel_piece:
                    sub_parts.append(camel_piece.lower())
        if len(sub_parts) > 1:
            tokens.extend(sub_parts)
    return tokens


def _chunk_bm25_text(chunk: CodeChunk) -> str:
    """Combine the same provenance + description + code fields used by Dense embedding."""
    qname = str(chunk.metadata.get("qualified_name") or chunk.context or "")
    parts = [chunk.file_path, qname, chunk.description, chunk.content]
    return "\n".join(p for p in parts if p)


class _BM25Index:
    """Lightweight deterministic Okapi BM25 index over a repository's CodeChunks."""

    def __init__(
        self,
        chunks: list[CodeChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for ch in chunks:
            toks = tokenize_code(_chunk_bm25_text(ch))
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                self._df[term] += 1

        self._n_docs = len(chunks)
        self._avgdl = (sum(self._doc_lens) / self._n_docs) if self._n_docs > 0 else 1.0

    def search(self, query: str, top_n: int = 20) -> list[tuple[CodeChunk, float]]:
        """Return top-`top_n` `(CodeChunk, bm25_score)` pairs sorted deterministically."""
        if self._n_docs == 0:
            return []
        q_terms = tokenize_code(query)
        if not q_terms:
            return []

        scored: list[tuple[float, str, CodeChunk]] = []
        for ch, tf, dl in zip(self.chunks, self._doc_tfs, self._doc_lens):
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df[term]
                idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
                score += idf * ((f * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, ch.id, ch))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(ch, sc) for sc, _, ch in scored[:top_n]]


class HybridRetriever:
    """
    B2 — Hybrid RAG baseline (Code-Aware BM25 + Dense Vector RRF, no Graph).

    Represents the strongest non-graph Code RAG paradigm: fuses exact lexical
    identifier matching (Okapi BM25) with dense semantic retrieval via standard
    Reciprocal Rank Fusion (Cormack et al., SIGIR 2009), under the shared token budget.
    """

    def __init__(
        self,
        repo_name: str,
        store: MetadataStore,
        vector_retriever: VectorRetriever | None = None,
        *,
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
    ) -> None:
        self.repo_name = repo_name
        self._store = store
        self._vector_retriever = vector_retriever
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self._bm25_index: _BM25Index | None = None

    def _get_bm25_index(self) -> _BM25Index:
        if self._bm25_index is None:
            repo_chunks = self._store.get_chunks_by_repo(self.repo_name)
            self._bm25_index = _BM25Index(repo_chunks)
        return self._bm25_index

    async def retrieve(
        self,
        question: str,
        seed_chunks: list[EvidenceChunk] | None = None,
        *,
        top_k: int | None = None,
        context_token_budget: int | None = None,
    ) -> RetrievalResult:
        """Run B2 (BM25 + Dense Vector RRF) and return a structured `RetrievalResult`."""
        ret_cfg = get_settings().retrieval
        eff_top_k = top_k if top_k is not None else ret_cfg.top_k
        eff_budget = (
            context_token_budget
            if context_token_budget is not None
            else ret_cfg.context_token_budget
        )

        if seed_chunks is None:
            if self._vector_retriever is None:
                raise ValueError("seed_chunks must be provided when vector_retriever is None")
            seed_chunks = await self._vector_retriever.retrieve_seeds(question, top_k=eff_top_k)

        bm25_hits = self._get_bm25_index().search(question, top_n=max(eff_top_k * 2, 20))

        # Build rank tables for RRF fusion
        vec_rank: dict[str, int] = {}
        vec_sim: dict[str, float] = {}
        chunk_by_id: dict[str, CodeChunk] = {}

        for rank, sc in enumerate(seed_chunks, 1):
            if sc.chunk_id not in vec_rank:
                vec_rank[sc.chunk_id] = rank
                vec_sim[sc.chunk_id] = sc.vector_score
                chunk_by_id[sc.chunk_id] = sc.chunk

        bm25_rank: dict[str, int] = {}
        for rank, (ch, _score) in enumerate(bm25_hits, 1):
            if ch.id not in bm25_rank:
                bm25_rank[ch.id] = rank
                chunk_by_id[ch.id] = ch

        if not chunk_by_id:
            return RetrievalResult(
                strategy="B2",
                question=question,
                fallback_reason="empty_hybrid_index",
            )

        w_bm25 = self.bm25_weight
        w_vec = 1.0 - w_bm25
        norm = float(self.rrf_k + 1)

        candidates: list[EvidenceChunk] = []
        for cid, ch in chunk_by_id.items():
            r_v = vec_rank.get(cid)
            r_b = bm25_rank.get(cid)
            rrf_score = 0.0
            if r_v is not None:
                rrf_score += w_vec / (self.rrf_k + r_v)
            if r_b is not None:
                rrf_score += w_bm25 / (self.rrf_k + r_b)
            score = min(1.0, norm * rrf_score)

            if r_v is not None and r_b is not None:
                via = "hybrid_rrf"
            elif r_b is not None:
                via = "bm25_lexical"
            else:
                via = "vector_seed"

            candidates.append(
                EvidenceChunk(
                    chunk=ch,
                    score=score,
                    vector_score=vec_sim.get(cid, 0.0),
                    hop_distance=0,
                    source_strategy="B2",
                    reached_via=via,
                )
            )

        selected, total_tokens = assemble_evidence(
            candidates,
            top_k=eff_top_k,
            context_token_budget=eff_budget,
        )
        seed_entities = list(dict.fromkeys(c.entity_id for c in selected if c.entity_id))

        logger.debug(
            f"HybridRetriever (B2): vec_seeds={len(seed_chunks)}, "
            f"bm25_hits={len(bm25_hits)}, selected={len(selected)}"
        )

        return RetrievalResult(
            strategy="B2",
            question=question,
            evidence=selected,
            seed_entities=seed_entities,
            traversed_nodes=seed_entities,
            traversed_edges=[],
            hop_distances={eid: 0 for eid in seed_entities},
            retrieval_scores={c.chunk_id: c.score for c in selected},
            total_tokens=total_tokens,
        )
