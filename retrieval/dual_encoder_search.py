"""
retrieval/dual_encoder_search.py — Dual-encoder hybrid retrieval
=================================================================
Queries TWO ChromaDB dense indexes simultaneously:
  1. all-MiniLM-L6-v2  (384-dim)  → corpus/index/chroma/
  2. BAAI/bge-large-en-v1.5 (1024-dim) → corpus/index/chroma_bge_large/

Results from both dense indexes + BM25 are merged with RRF, then
deduped and capped at MAX_RERANK_CANDIDATES.

RRF with 3 lists → each chunk can score up to 3 × 1/(k+rank).
Chunks retrieved by both dense models get a natural boost.

Public functions
----------------
dual_hybrid_search(query, top_k=None) -> list[dict]
dual_multi_query_search(sub_queries, top_k=None) -> list[dict]
"""

import importlib.util as _ilu
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Bootstrap config
# ---------------------------------------------------------------------------
ROOT  = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

DENSE_TOP_K:            int  = _cfg.DENSE_TOP_K
SPARSE_TOP_K:           int  = _cfg.SPARSE_TOP_K
MAX_RERANK_CANDIDATES:  int  = _cfg.MAX_RERANK_CANDIDATES
RRF_K:                  int  = _cfg.RRF_K
CORPUS_INDEX_DIR:       Path = _cfg.CORPUS_INDEX_DIR

import chromadb
from chromadb.utils import embedding_functions
from corpus.index_store import load_bm25, load_chunks
from retrieval.anchor_retriever import anchor_chunk_lookup

# ---------------------------------------------------------------------------
# Lazy-loaded indexes
# ---------------------------------------------------------------------------
_chroma_minilm   = None   # all-MiniLM-L6-v2  (existing index)
_chroma_bge      = None   # BAAI/bge-large-en-v1.5 (new index)
_bm25            = None
_bm25_ids        = None
_chunks          = None


def _get_indexes():
    """Lazy-init both ChromaDB collections, BM25 and chunk store."""
    global _chroma_minilm, _chroma_bge, _bm25, _bm25_ids, _chunks

    if _chroma_minilm is None:
        ef_minilm = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        client = chromadb.PersistentClient(
            path=str(CORPUS_INDEX_DIR / "chroma")
        )
        _chroma_minilm = client.get_collection(
            name="income_tax_chunks",
            embedding_function=ef_minilm,
        )

    if _chroma_bge is None:
        ef_bge = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="BAAI/bge-large-en-v1.5"
        )
        client_bge = chromadb.PersistentClient(
            path=str(CORPUS_INDEX_DIR / "chroma_bge_large")
        )
        _chroma_bge = client_bge.get_collection(
            name="income_tax_chunks",
            embedding_function=ef_bge,
        )

    if _bm25 is None:
        _bm25, _bm25_ids = load_bm25()

    if _chunks is None:
        _chunks = load_chunks()

    return _chroma_minilm, _chroma_bge, _bm25, _bm25_ids, _chunks


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def _dense_ranked_minilm(query: str, top_k: int) -> list:
    chroma_minilm, _, _, _, _ = _get_indexes()
    result = chroma_minilm.query(query_texts=[query], n_results=top_k)
    return result["ids"][0]


def _dense_ranked_bge(query: str, top_k: int) -> list:
    _, chroma_bge, _, _, _ = _get_indexes()
    result = chroma_bge.query(query_texts=[query], n_results=top_k)
    return result["ids"][0]


def _bm25_ranked(query: str, top_k: int) -> list:
    _, _, bm25, bm25_ids, _ = _get_indexes()
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    ranked = sorted(
        ((i, s) for i, s in enumerate(scores) if s > 0),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    return [bm25_ids[i] for i, _ in ranked]


def _rrf_merge(ranked_lists: list, k: int = None) -> dict:
    if k is None:
        k = RRF_K
    scores: dict = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def dual_hybrid_search(query: str, top_k: Optional[int] = None) -> list:
    """
    Query MiniLM index + BGE-large index + BM25, merge with RRF (3 lists).

    Returns list of dicts sorted by rrf_score descending.
    """
    dk = top_k if top_k is not None else DENSE_TOP_K
    sk = top_k if top_k is not None else SPARSE_TOP_K

    minilm_ranked = _dense_ranked_minilm(query, dk)
    bge_ranked    = _dense_ranked_bge(query, dk)
    bm25_ranked   = _bm25_ranked(query, sk)

    rrf_scores = _rrf_merge([minilm_ranked, bge_ranked, bm25_ranked])

    _, _, _, _, chunks = _get_indexes()

    results = []
    for chunk_id, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
        entry = {"chunk_id": chunk_id, "rrf_score": score}
        if chunk_id in chunks:
            meta = chunks[chunk_id]
            entry.update({
                "section_title": meta.get("section_title", ""),
                "doc_type":      meta.get("doc_type", ""),
                "doc_id":        meta.get("doc_id", ""),
                "text":          meta.get("text", ""),
                "page_start":    meta.get("page_start"),
                "page_end":      meta.get("page_end"),
            })
        results.append(entry)

    return results


def dual_multi_query_search(
    sub_queries: list,
    top_k: Optional[int] = None,
) -> list:
    """
    Run dual_hybrid_search for every sub-query, union, dedup, cap.
    Same interface as multi_query_search in hybrid_search.py.
    """
    best: dict = {}
    _, _, _, _, chunks = _get_indexes()

    for sq in sub_queries:
        query        = sq.get("query", "")
        section_hint = sq.get("section_hint", "") or ""

        if not query:
            continue

        for result in dual_hybrid_search(query, top_k=top_k):
            cid = result["chunk_id"]
            if cid not in best or result["rrf_score"] > best[cid]["rrf_score"]:
                best[cid] = result

        if section_hint.strip():
            for anchor in anchor_chunk_lookup(section_hint, chunks, top_k=3):
                cid = anchor["chunk_id"]
                if cid not in best or anchor["rrf_score"] > best[cid]["rrf_score"]:
                    best[cid] = anchor

    sorted_results = sorted(best.values(), key=lambda x: x["rrf_score"], reverse=True)
    return sorted_results[:MAX_RERANK_CANDIDATES]
