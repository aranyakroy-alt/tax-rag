"""
retrieval/reranker.py — Cross-encoder reranker (MaxSim edition)
================================================================
Reranks candidate chunks using cross-encoder/ms-marco-MiniLM-L-6-v2.

MaxSim scoring (exp/maxsim-reranker branch)
-------------------------------------------
Instead of scoring (full_situation, passage), we score each chunk against
EVERY sub-query produced by the decomposer and take the MAX score:

    chunk_score = max(score(sq, passage) for sq in sub_queries)

Why this helps:
  - ms-marco was trained on SHORT web queries, not long narratives
  - Sub-queries are already short, keyword-dense, legal-style
    e.g. "Section 64(1A) minor child income clubbing HUF partial partition"
  - A chunk only needs to match ONE sub-query well to be relevant
  - Rescues chunks that score negatively against the full situation but
    are highly relevant to a specific sub-aspect

Passage side (Option 3)
-----------------------
Score against context_header ONLY (not header + full text).
The context_header is a Haiku-generated 2-sentence natural language summary —
stylistically much closer to ms-marco web passages than raw statute text.
Full text is still stored and sent to Claude; it's only excluded from scoring.

Fallback
--------
If sub_queries is not provided, falls back to original behaviour:
score (situation_text, context_header + text) — backward compatible.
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
    sub_queries: Optional[List[dict]] = None,
) -> List[dict]:
    """
    Cross-encoder reranking of candidate chunks.

    Parameters
    ----------
    query               : str        — original user situation (used as fallback
                                       if sub_queries not provided)
    candidate_chunk_ids : list[str]  — chunk_ids to score
    chunks_store        : dict       — chunk_id → chunk metadata
    top_n               : int        — results to return (default MAX_FINAL_CHUNKS)
    sub_queries         : list[dict] — decomposed sub-queries, each with a "query"
                                       or "aspect" key. When provided, MaxSim scoring
                                       is used: chunk_score = max over sub-queries.

    Returns
    -------
    list[dict] sorted by score descending, each dict has:
        chunk_id, score, matched_query (which sub-query got the best score),
        section_title, doc_type, doc_id, text, context_header, page_start, page_end
    """
    if top_n is None:
        top_n = MAX_FINAL_CHUNKS

    if not candidate_chunk_ids:
        return []

    model = _get_model()

    # Build valid (chunk_id, passage) pairs
    # Passage = context_header only (Option 3) — closer to ms-marco web-style text
    # Full text is preserved in result dict for Claude; excluded from scoring only
    valid_ids = []
    passages  = []
    for cid in candidate_chunk_ids:
        chunk = chunks_store.get(cid)
        if chunk is None:
            continue
        header = chunk.get("context_header", "")
        text   = chunk.get("text", "")
        # Use header if available (natural language, ms-marco friendly)
        # Fall back to first 200 chars of text if no header
        passage = header if header else text[:200]
        valid_ids.append(cid)
        passages.append(passage)

    if not valid_ids:
        return []

    # ── Structural header penalty ─────────────────────────────────────────────
    # CHAPTER/PART header chunks contain only a chapter heading — no actionable
    # legal content.  They rank high because their text mentions "CHAPTER VIA
    # DEDUCTIONS TO BE MADE…" which matches deduction queries semantically.
    # Apply a fixed penalty so they only appear in top-N if nothing better exists.
    HEADER_PENALTY = 3.0   # subtracted from raw cross-encoder score (range ≈ -12 to 0)
    header_ids = set()
    for cid in valid_ids:
        chunk = chunks_store.get(cid, {})
        title = chunk.get("section_title", "")
        text  = chunk.get("text", "").strip()[:40].upper()
        if (title.startswith("CHAPTER") or title.startswith("PART ") or
                title.startswith("SCHEDULE")):
            # Only penalise if text is also structural (starts with chapter keyword)
            # or very short — real sections that happen to start with §80A etc. are fine
            word_count = len(chunk.get("text", "").split())
            if word_count < 120 or text.startswith("CHAPTER") or text.startswith("PART "):
                header_ids.add(cid)


    if sub_queries:
        # Extract query strings from sub-query dicts
        sq_texts = [
            sq.get("query") or sq.get("aspect") or sq.get("question") or ""
            for sq in sub_queries
        ]
        sq_texts = [s for s in sq_texts if s.strip()]  # drop empty

        if sq_texts:
            # Score every (sub_query, passage) pair in one batched call
            # Shape: len(sq_texts) × len(passages) pairs
            all_pairs = [
                (sq, passage)
                for sq in sq_texts
                for passage in passages
            ]
            all_scores = model.predict(all_pairs)  # flat list

            n_chunks = len(passages)
            n_queries = len(sq_texts)

            # Reshape into matrix [n_queries][n_chunks] and take max per chunk
            final_scores = []
            best_queries  = []
            for ci in range(n_chunks):
                chunk_scores = [
                    float(all_scores[qi * n_chunks + ci])
                    for qi in range(n_queries)
                ]
                best_qi = int(max(range(n_queries), key=lambda i: chunk_scores[i]))
                final_scores.append(chunk_scores[best_qi])
                best_queries.append(sq_texts[best_qi])

            scored = []
            for cid, score, best_q in zip(valid_ids, final_scores, best_queries):
                chunk = chunks_store[cid]
                # Apply structural header penalty
                adjusted_score = score - HEADER_PENALTY if cid in header_ids else score
                scored.append({
                    "chunk_id":       cid,
                    "score":          adjusted_score,
                    "matched_query":  best_q,   # which sub-query fired
                    "section_title":  chunk.get("section_title", ""),
                    "doc_type":       chunk.get("doc_type", ""),
                    "doc_id":         chunk.get("doc_id", ""),
                    "text":           chunk.get("text", ""),
                    "context_header": chunk.get("context_header", ""),
                    "page_start":     chunk.get("page_start"),
                    "page_end":       chunk.get("page_end"),
                })
            scored.sort(key=lambda x: x["score"], reverse=True)
            return scored[:top_n]

    # ── Fallback: original single-query scoring ───────────────────────────────
    pairs  = [(query, p) for p in passages]
    scores = model.predict(pairs)

    scored = []
    for cid, score in zip(valid_ids, scores):
        chunk = chunks_store[cid]
        scored.append({
            "chunk_id":       cid,
            "score":          float(score),
            "matched_query":  query[:80],
            "section_title":  chunk.get("section_title", ""),
            "doc_type":       chunk.get("doc_type", ""),
            "doc_id":         chunk.get("doc_id", ""),
            "text":           chunk.get("text", ""),
            "context_header": chunk.get("context_header", ""),
            "page_start":     chunk.get("page_start"),
            "page_end":       chunk.get("page_end"),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_n]
