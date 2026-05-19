"""
retrieval/second_pass_retriever.py — Targeted recovery retrieval
=================================================================
Fires ONLY when hypothesis_verifier finds unvalidated sections OR
coverage < 0.5 after the first retrieval + rerank pass.

Strategy: construct one tightly scoped query per unvalidated section,
using the section number literally + hypothesis keywords, and run a
targeted dual-encoder search. Returns the additional chunks for merging
with the existing ranked set.

Keeps the second pass lightweight:
  - At most MAX_SECOND_PASS_QUERIES queries
  - DENSE_TOP_K / 2 candidates per query (half the normal volume)
  - No citation graph traversal (avoids cascading latency)

Public function
---------------
second_pass(unvalidated_sections, hypothesis, existing_chunk_ids) -> list[str]
    Returns chunk_ids NOT already in the existing ranked set.
"""

import importlib.util as _ilu
from pathlib import Path
from typing import List, Set

# ---------------------------------------------------------------------------
# Bootstrap config
# ---------------------------------------------------------------------------
ROOT  = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

DENSE_TOP_K:           int = _cfg.DENSE_TOP_K
SPARSE_TOP_K:          int = _cfg.SPARSE_TOP_K
MAX_RERANK_CANDIDATES: int = _cfg.MAX_RERANK_CANDIDATES

MAX_SECOND_PASS_QUERIES = 4   # cap to avoid latency blowup

# ---------------------------------------------------------------------------
# Query builder
# ---------------------------------------------------------------------------

def _build_queries(unvalidated_sections: List[str], hypothesis: dict) -> List[dict]:
    """
    Build one targeted query dict per unvalidated section.
    Uses section number literally + top hypothesis keywords.
    """
    keywords = hypothesis.get("keywords", [])
    kw_str   = " ".join(keywords[:3]) if keywords else ""

    queries = []
    for sec in unvalidated_sections[:MAX_SECOND_PASS_QUERIES]:
        q = f"Section {sec} {kw_str}".strip()
        queries.append({
            "query":        q,
            "type":         "tangible",
            "section_hint": sec,
        })
    return queries


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def second_pass(
    unvalidated_sections: List[str],
    hypothesis: dict,
    existing_chunk_ids: Set[str],
) -> List[str]:
    """
    Perform a targeted second retrieval pass for unvalidated sections.

    Parameters
    ----------
    unvalidated_sections : list[str]  — sections with status="unvalidated"
    hypothesis           : dict       — from generate_hypothesis() (for keywords)
    existing_chunk_ids   : set[str]   — chunk_ids already in the ranked set
                                        (used to return only NEW chunks)

    Returns
    -------
    list[str] — new chunk_ids not already in existing_chunk_ids
    """
    if not unvalidated_sections:
        return []

    from retrieval.dual_encoder_search import dual_multi_query_search

    targeted_queries = _build_queries(unvalidated_sections, hypothesis)
    if not targeted_queries:
        return []

    # Run retrieval with reduced top_k to keep latency low
    reduced_top_k = max(5, DENSE_TOP_K // 2)
    candidates = dual_multi_query_search(
        targeted_queries,
        top_k=reduced_top_k,
    )

    # Return only chunk_ids not already present in the ranked set
    new_ids = [
        c["chunk_id"] for c in candidates
        if c.get("chunk_id") and c["chunk_id"] not in existing_chunk_ids
    ]
    return new_ids
