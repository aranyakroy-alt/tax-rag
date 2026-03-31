"""
retrieval/anchor_retriever.py — Section-pinned anchor chunk lookup
==================================================================
Client-side scan of chunks_store by section_title prefix.
Guarantees at least one chunk for a known section reaches the reranker.

Public API
----------
anchor_chunk_lookup(section_hint, chunks_store, top_k=3) -> list[dict]
merge_anchors(ranked_results, anchor_candidates) -> list[dict]
"""

import re
from typing import Dict, List

# Hardcoded chunk_id overrides for sections whose section_title prefix is
# ambiguous or absent in the corpus (OCR artefacts, amendment chunks, etc.).
# Keys are normalised (lowercase alphanumeric only) hint strings.
_SECTION_OVERRIDES: Dict[str, List[str]] = {
    # Section 16(ia) — standard deduction for salaried employees.
    # Title in corpus is "16. D" but norm("16ia")="16ia" ≠ norm("16. D")="16d".
    # NOTE: keys must be _norm()-normalised (lowercase alphanumeric only).
    "16ia":   ["IT_ACT_1961_0256"],
    # Section 115BAC — new-regime tax slabs.
    # Not directly titled in corpus; covered by amendment chunk "37. I".
    "115bac": ["IT_ACT_2024_NO2_0044"],
    # Section 6(1A) / 6(1) — residential status.
    # norm("6(1a)")="61a" accidentally prefix-matches "61. A" (unrelated section).
    "61a":    ["IT_ACT_1961_0055", "IT_ACT_1961_0056"],
    "61":     ["IT_ACT_1961_0055"],
    # Section 24(b) — deductions from income from house property.
    # norm("24b")="24b" prefix-matches "24. B" (birth certificates, wrong).
    # Correct chunk is IT_ACT_1961_0275 titled "24. D".
    "24b":    ["IT_ACT_1961_0275"],
    # Section 80CCD(2) — employer NPS contribution (allowed in new regime at 14%).
    # The prefix "80ccd" would match ALL three 80CCD chunks (0740, 0741, 0742).
    # Chunk 0740 contains 80CCD(1) and (1B) text — old-regime deductions — which
    # causes regime violations for new-regime users.  Pin to only chunk 0741
    # which contains sub-section (2) (employer contribution) text.
    "80ccd2":   ["IT_ACT_1961_0741"],
    # Section 80CCD(1B) — self NPS over-and-above contribution (old regime only).
    # Pin to chunk 0740 which contains both (1) and (1B) sub-sections.
    "80ccd1b":  ["IT_ACT_1961_0740"],
}


def _norm(s: str) -> str:
    """Strip to lowercase alphanumerics only."""
    return re.sub(r'[^a-z0-9]', '', s.lower()) if s else ''


def _title_matches_hint(section_title: str, hint_norm: str) -> bool:
    """True when normalised section_title starts with hint_norm."""
    return _norm(section_title).startswith(hint_norm)


def anchor_chunk_lookup(
    section_hint: str,
    chunks_store: Dict,
    top_k: int = 3,
) -> List[dict]:
    """
    Scan chunks_store for chunks whose section_title matches section_hint.

    Pass 1 — strict prefix: norm(title).startswith(norm(hint))
      '80CCD1B' norm='80ccd1b' vs title '80CCD. D' norm='80ccdd' -> no match
      '80CCD'   norm='80ccd'   vs title '80CCD. D' norm='80ccdd' -> YES (startswith)
      '87A'     norm='87a'     vs title '87A. R'   norm='87ar'   -> YES

    Pass 2 — base fallback: strip sub-section suffix from hint, retry
      '80CCD1B' -> base '80CCD' -> matches '80CCD. D' titles

    Returns up to top_k dicts with anchor=True, rrf_score=999.0.
    """
    if not section_hint or not section_hint.strip():
        return []

    hint_norm = _norm(section_hint)
    if not hint_norm:
        return []

    results = []
    seen: set = set()

    # Pass 0: hardcoded overrides for ambiguous / absent section titles
    if hint_norm in _SECTION_OVERRIDES:
        for cid in _SECTION_OVERRIDES[hint_norm]:
            if cid in chunks_store and cid not in seen:
                results.append(_make_anchor(cid, chunks_store[cid], section_hint))
                seen.add(cid)
        if results:
            return results[:top_k]

    # Pass 1: strict normalised prefix
    for cid, chunk in chunks_store.items():
        if cid in seen:
            continue
        if _title_matches_hint(chunk.get('section_title', ''), hint_norm):
            results.append(_make_anchor(cid, chunk, section_hint))
            seen.add(cid)
            if len(results) >= top_k:
                return results

    # Pass 2: try numeric base (e.g. '80CCD1B' -> '80CCD')
    if not results:
        m = re.match(r'^([0-9]+[A-Z]+)', section_hint.upper())
        if m:
            base_norm = _norm(m.group(1))
            if base_norm and base_norm != hint_norm:
                for cid, chunk in chunks_store.items():
                    if cid in seen:
                        continue
                    if _title_matches_hint(chunk.get('section_title', ''), base_norm):
                        results.append(_make_anchor(cid, chunk, section_hint))
                        seen.add(cid)
                        if len(results) >= top_k:
                            return results

    return results


def _make_anchor(cid: str, chunk: Dict, hint: str) -> dict:
    return {
        "chunk_id":       cid,
        "rrf_score":      999.0,
        "anchor":         True,
        "section_hint":   hint,
        "section_title":  chunk.get("section_title", ""),
        "doc_type":       chunk.get("doc_type", ""),
        "doc_id":         chunk.get("doc_id", ""),
        "text":           chunk.get("text", ""),
        "context_header": chunk.get("context_header", ""),
        "page_start":     chunk.get("page_start"),
        "page_end":       chunk.get("page_end"),
    }


def merge_anchors(
    ranked_results: List[dict],
    anchor_candidates: List[dict],
) -> List[dict]:
    """
    Force-append anchor chunks not already in ranked_results.
    Appended after the ranked list so highest-scored chunks stay at top.
    """
    ranked_ids = {r["chunk_id"] for r in ranked_results}
    additions: List[dict] = []
    seen_in_additions: set = set()

    for ac in anchor_candidates:
        cid = ac.get("chunk_id")
        if not cid or cid in ranked_ids or cid in seen_in_additions:
            continue
        additions.append({
            "chunk_id":       cid,
            "score":          0.0,
            "anchor":         True,
            "section_title":  ac.get("section_title", ""),
            "doc_type":       ac.get("doc_type", ""),
            "doc_id":         ac.get("doc_id", ""),
            "text":           ac.get("text", ""),
            "context_header": ac.get("context_header", ""),
            "page_start":     ac.get("page_start"),
            "page_end":       ac.get("page_end"),
        })
        seen_in_additions.add(cid)

    return ranked_results + additions
