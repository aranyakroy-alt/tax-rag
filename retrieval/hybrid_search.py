"""
retrieval/hybrid_search.py — Dense + BM25 hybrid retrieval with RRF merge
==========================================================================
Combines ChromaDB dense (embedding) retrieval and BM25 sparse retrieval
using Reciprocal Rank Fusion (RRF).

RRF formula
-----------
  score(d) += 1 / (k + rank)   for each ranked list, k = 60

Each document accumulates scores from both lists. Documents only in one
list still get an RRF contribution from that list alone.

Public functions
----------------
hybrid_search(query, top_k=10) -> list[dict]
    Run dense + BM25 for a single query string, merge with RRF.
    Each result dict: {"chunk_id": str, "rrf_score": float, ...metadata}

multi_query_search(sub_queries, top_k=None) -> list[dict]
    Run hybrid_search for every sub-query dict in the list.
    Union all per-query results.
    Deduplicate: keep the HIGHEST rrf_score per chunk_id.
    Cap the final list at MAX_RERANK_CANDIDATES (default 40).
    The cap is applied AFTER deduplication — guarantees no duplicates
    and respects the global candidate budget.
"""

import importlib.util as _ilu
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py (avoids config/ package shadow)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

DENSE_TOP_K:           int = _cfg.DENSE_TOP_K            # default 10
SPARSE_TOP_K:          int = _cfg.SPARSE_TOP_K           # default 10
MAX_RERANK_CANDIDATES: int = _cfg.MAX_RERANK_CANDIDATES  # default 40
RRF_K:                 int = _cfg.RRF_K                  # default 60

from corpus.index_store import get_chroma_collection, load_bm25, load_chunks
from retrieval.anchor_retriever import anchor_chunk_lookup

# Lazy-loaded at first call — loading ChromaDB + BM25 once per process
_chroma = None
_bm25   = None
_bm25_ids = None
_chunks = None


def _get_indexes():
    """Lazy-initialise ChromaDB, BM25, and chunk store."""
    global _chroma, _bm25, _bm25_ids, _chunks
    if _chroma is None:
        _chroma = get_chroma_collection()
    if _bm25 is None:
        _bm25, _bm25_ids = load_bm25()
    if _chunks is None:
        _chunks = load_chunks()
    return _chroma, _bm25, _bm25_ids, _chunks


# ---------------------------------------------------------------------------
# Core retrieval helpers
# ---------------------------------------------------------------------------

def _dense_ranked(query: str, top_k: int) -> list:
    """
    Query ChromaDB and return an ordered list of chunk_ids (best first).
    """
    chroma, _, _, _ = _get_indexes()
    result = chroma.query(query_texts=[query], n_results=top_k)
    return result["ids"][0]   # list of chunk_ids, ranked by cosine similarity


def _bm25_ranked(query: str, top_k: int) -> list:
    """
    Score with BM25 and return an ordered list of chunk_ids (best first).
    """
    _, bm25, bm25_ids, _ = _get_indexes()
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    # Sort indices descending by score; take top_k with score > 0
    ranked = sorted(
        ((i, s) for i, s in enumerate(scores) if s > 0),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    return [bm25_ids[i] for i, _ in ranked]


# ---------------------------------------------------------------------------
# RRF merge
# ---------------------------------------------------------------------------

def _rrf_merge(ranked_lists: list, k: int = None) -> dict:
    """
    Given a list of ranked chunk_id lists, compute RRF scores.
    Returns {chunk_id: rrf_score}.
    """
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

def hybrid_search(query: str, top_k: Optional[int] = None) -> list:
    """
    Run dense + BM25 retrieval for a single query, merge with RRF.

    Parameters
    ----------
    query  : str  — search string
    top_k  : int  — how many results to request from each retrieval system
                    (defaults to config DENSE_TOP_K / SPARSE_TOP_K)

    Returns
    -------
    List of dicts sorted by rrf_score descending:
    [{"chunk_id": str, "rrf_score": float, "section_title": str,
      "doc_type": str, "text": str, ...}, ...]
    """
    dk = top_k if top_k is not None else DENSE_TOP_K
    sk = top_k if top_k is not None else SPARSE_TOP_K

    dense_ranked = _dense_ranked(query, dk)
    bm25_ranked  = _bm25_ranked(query, sk)

    rrf_scores = _rrf_merge([dense_ranked, bm25_ranked])

    _, _, _, chunks = _get_indexes()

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


def multi_query_search(
    sub_queries: list,
    top_k: Optional[int] = None,
) -> list:
    """
    Run hybrid_search for every sub-query, union results, deduplicate,
    and cap at MAX_RERANK_CANDIDATES.

    Parameters
    ----------
    sub_queries : list of dicts with at least {"query": str}.
                  The "type" and "section_hint" fields are accepted.
                  When section_hint is non-empty, an anchor lookup is
                  also run to guarantee that section's chunk survives
                  into the reranker candidate set.
    top_k       : per-query top_k passed to hybrid_search (default from config)

    Returns
    -------
    Deduplicated list of result dicts, capped at MAX_RERANK_CANDIDATES,
    sorted by rrf_score descending (anchor chunks have rrf_score=999.0
    and are always first after deduplication). Cap is applied AFTER
    deduplication.
    """
    best: dict = {}   # chunk_id -> best result dict seen so far

    _, _, _, chunks = _get_indexes()

    for sq in sub_queries:
        query        = sq.get("query", "")
        section_hint = sq.get("section_hint", "") or ""

        if not query:
            continue

        # --- Standard hybrid retrieval ---
        for result in hybrid_search(query, top_k=top_k):
            cid = result["chunk_id"]
            if cid not in best or result["rrf_score"] > best[cid]["rrf_score"]:
                best[cid] = result

        # --- Anchor lookup for known section numbers ---
        if section_hint.strip():
            for anchor in anchor_chunk_lookup(section_hint, chunks, top_k=3):
                cid = anchor["chunk_id"]
                # rrf_score=999.0 always wins dedup — anchor is never evicted
                if cid not in best or anchor["rrf_score"] > best[cid]["rrf_score"]:
                    best[cid] = anchor

    # Sort by best RRF score descending, then cap
    sorted_results = sorted(best.values(), key=lambda x: x["rrf_score"], reverse=True)
    return sorted_results[:MAX_RERANK_CANDIDATES]
