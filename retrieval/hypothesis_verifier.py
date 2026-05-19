"""
retrieval/hypothesis_verifier.py — Post-rerank hypothesis verification
=======================================================================
Checks each section in hypothesis["expected_sections"] against the
top-N ranked chunks using two independent signals:

  section_match  — section number appears in chunk section_title or text
  keyword_match  — hypothesis keywords appear in chunk text

Graduated status per section:
  "validated"   — section_match=True  AND keyword_match=True  (strongest)
  "weak_match"  — section_match=False AND keyword_match=True  (topically present)
  "unvalidated" — section_match=False AND keyword_match=False (not found)

Coverage float = fraction of expected_sections with status != "unvalidated"

Public functions
----------------
verify(hypothesis, ranked_chunks) -> dict
get_unvalidated(verification) -> list[str]
any_unvalidated(verification) -> bool
"""

import re
from typing import Dict, List

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalise(s: str) -> str:
    """Strip punctuation and lowercase for robust matching."""
    return re.sub(r"[^a-z0-9]", "", s.lower()) if s else ""


def _section_in_chunk(section: str, chunk: dict) -> bool:
    """
    True if the section number appears in the chunk's section_title or
    first 500 chars of text.

    Uses sub-section-aware matching (same logic as benchmark_all.py):
      - base = part before '(' e.g. "6" from "6(1)"
      - sub  = '(' + rest   e.g. "(1)" from "6(1)"
    Checks:
      1. Normalised full string in title or normalised text
      2. Title starts with base AND sub appears in raw text
      3. Raw section string (no spaces) appears in raw text
    """
    if not section:
        return False

    s         = re.sub(r"[^a-z0-9]", "", section.lower())
    base      = section.split("(")[0].strip().lower().replace(" ", "")
    sub       = ("(" + section.split("(", 1)[1].lower()) if "(" in section else ""

    title_raw = chunk.get("section_title", "").lower()
    title     = re.sub(r"[^a-z0-9]", "", title_raw)
    text_raw  = chunk.get("text", "").lower()[:500]
    text_norm = re.sub(r"[^a-z0-9]", "", text_raw)

    # 1. Direct normalised match
    if s in title or s in text_norm:
        return True

    # 2. Sub-section-aware: title base matches AND sub in raw text
    if sub:
        title_base = re.sub(r"[^a-z0-9]", "", base)
        if title.startswith(title_base) and sub in text_raw:
            return True

    # 3. Raw string fallback (e.g. "section 6(1)" in text)
    raw = section.lower().replace(" ", "")
    if raw in text_raw.replace(" ", "") or ("section" + raw) in text_raw.replace(" ", ""):
        return True

    return False


def _keywords_in_chunk(keywords: List[str], chunk: dict) -> bool:
    """
    True if ANY keyword from the hypothesis appears in the chunk text
    (case-insensitive, first 500 chars).
    """
    if not keywords:
        return False

    text = (
        chunk.get("context_header", "") + " " + chunk.get("text", "")
    ).lower()[:500]

    return any(kw.lower() in text for kw in keywords if kw)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def verify(hypothesis: dict, ranked_chunks: List[dict]) -> dict:
    """
    Verify hypothesis expected_sections against the top-N ranked chunks.

    Parameters
    ----------
    hypothesis     : dict       — output of generate_hypothesis()
    ranked_chunks  : list[dict] — post-rerank chunk dicts (each has chunk_id,
                                  section_title, text, context_header, score)

    Returns
    -------
    dict keyed by section string, plus "coverage" float and "summary":
    {
        "6(1A)":   {"section_match": True,  "keyword_match": True,  "status": "validated"},
        "87A":     {"section_match": False, "keyword_match": True,  "status": "weak_match"},
        "80CCD1B": {"section_match": False, "keyword_match": False, "status": "unvalidated"},
        "coverage": 0.67,
        "summary":  {"validated": [...], "weak_match": [...], "unvalidated": [...]},
    }
    """
    expected_sections = hypothesis.get("expected_sections", [])
    keywords          = hypothesis.get("keywords", [])
    result: Dict      = {}

    for sec in expected_sections:
        sec_match = any(_section_in_chunk(sec, c) for c in ranked_chunks)
        kw_match  = any(_keywords_in_chunk(keywords, c) for c in ranked_chunks)

        if sec_match and kw_match:
            status = "validated"
        elif sec_match:
            status = "weak_match"   # section found, keywords not — still counts as covered
        elif kw_match:
            status = "weak_match"   # keywords found but section not pinpointed
        else:
            status = "unvalidated"

        result[sec] = {
            "section_match": sec_match,
            "keyword_match": kw_match,
            "status":        status,
        }

    # Coverage = fraction with status != "unvalidated"
    if expected_sections:
        covered = sum(
            1 for v in result.values()
            if v["status"] != "unvalidated"
        )
        coverage = covered / len(expected_sections)
    else:
        coverage = 1.0  # no expected sections → nothing to verify → full coverage

    # Build summary buckets for easy downstream consumption
    summary = {"validated": [], "weak_match": [], "unvalidated": []}
    for sec, info in result.items():
        summary[info["status"]].append(sec)

    result["coverage"] = coverage
    result["summary"]  = summary
    return result


def get_unvalidated(verification: dict) -> List[str]:
    """Return list of sections with status == 'unvalidated'."""
    return verification.get("summary", {}).get("unvalidated", [])


def any_unvalidated(verification: dict) -> bool:
    """True if any expected section is unvalidated."""
    return bool(get_unvalidated(verification))
