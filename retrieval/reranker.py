"""
retrieval/reranker.py — Cross-encoder reranker
================================================
Reranks candidate chunks against the original user situation using
cross-encoder/ms-marco-MiniLM-L-6-v2.

The cross-encoder scores relevance of a (query, passage) pair jointly,
giving much better relevance judgement than bi-encoder dot-product.

Critical rule
-------------
Always rerank against the ORIGINAL situation text, never against a
sub-query. Sub-queries are narrow; the situation is what the user
actually needs answered.

Input format to model
---------------------
  query   : situation_text  (the original user situation)
  passage : context_header + "\n" + chunk_text

The context_header provides doc/section provenance; the chunk_text
carries the legal content. Concatenating them gives the cross-encoder
full context about what section the passage comes from.

Public function
---------------
rerank(query, candidate_chunk_ids, chunks_store, top_n=10) -> list[dict]
    Returns top_n results sorted by score descending.
    Each result: {"chunk_id": str, "score": float, ...chunk metadata}
"""

import importlib.util as _ilu
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py (avoids config/ package shadow)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

RERANKER_MODEL: str  = _cfg.RERANKER_MODEL    # cross-encoder/ms-marco-MiniLM-L-6-v2
MAX_FINAL_CHUNKS: int = _cfg.MAX_FINAL_CHUNKS  # default 10

# Lazy-loaded — model initialisation takes ~1s
_model = None


def _get_model():
    """Lazy-load the cross-encoder model (once per process)."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(RERANKER_MODEL)
    return _model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def rerank(
    query: str,
    candidate_chunk_ids: List[str],
    chunks_store: Dict,
    top_n: Optional[int] = None,
    sub_queries=None,   # accepted but unused on this branch (MaxSim is on exp/maxsim-reranker)
) -> List[dict]:
    """
    Cross-encoder reranking of candidate chunks.

    Parameters
    ----------
    query               : str   — ORIGINAL user situation text.
                                  Never pass a sub-query here.
    candidate_chunk_ids : list  — chunk_ids to score (from hybrid_search /
                                  graph_traverser output)
    chunks_store        : dict  — chunk_id → chunk metadata dict
                                  (must contain 'context_header' and 'text')
    top_n               : int   — number of results to return
                                  (defaults to config MAX_FINAL_CHUNKS = 10)

    Returns
    -------
    List of dicts sorted by score descending, length == min(top_n, len(candidates)):
    [{"chunk_id": str, "score": float, "section_title": str,
      "doc_type": str, "text": str, ...}, ...]
    """
    if top_n is None:
        top_n = MAX_FINAL_CHUNKS

    if not candidate_chunk_ids:
        return []

    model = _get_model()

    # Build (query, passage) pairs for the cross-encoder
    # Only include candidates that exist in chunks_store
    pairs   = []
    valid_ids = []
    for cid in candidate_chunk_ids:
        chunk = chunks_store.get(cid)
        if chunk is None:
            continue
        header  = chunk.get("context_header", "")
        text    = chunk.get("text", "")
        passage = f"{header}\n{text}" if header else text
        pairs.append((query, passage))
        valid_ids.append(cid)

    if not pairs:
        return []

    # Score all pairs in one batch call
    scores = model.predict(pairs)

    # Build result dicts
    scored = []
    for cid, score in zip(valid_ids, scores):
        chunk = chunks_store[cid]
        entry = {
            "chunk_id":      cid,
            "score":         float(score),
            "section_title": chunk.get("section_title", ""),
            "doc_type":      chunk.get("doc_type", ""),
            "doc_id":        chunk.get("doc_id", ""),
            "text":          chunk.get("text", ""),
            "context_header": chunk.get("context_header", ""),
            "page_start":    chunk.get("page_start"),
            "page_end":      chunk.get("page_end"),
        }
        scored.append(entry)

    # Sort by score descending, return top_n
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_n]
