"""
retrieval/hypothesis_generator.py — Hypothesis-first query generator
=====================================================================
Runs ALONGSIDE retrieval/decomposer.py (does NOT replace it).

Philosophy
----------
The decomposer produces concept-level sub-queries ("NPS deduction limit").
This module does the opposite: it asks Haiku to ANSWER the situation first
from parametric knowledge, then produce retrieval queries that target the
exact section numbers named in that answer.

This guarantees that section tokens like "6(1A)" or "80CCD1B" appear
literally in at least one query string — which BM25 requires for a token
match that dense retrieval alone cannot provide.

Output
------
{
    "intent":            str,   # one-line description of what user needs
    "hypothesis":        str,   # LLM's answer to the situation before retrieval
    "expected_sections": list,  # ["6(1)", "6(1A)"] — sections LLM believes apply
    "keywords":          list,  # ["deemed resident", "120 days"] — BM25 + verifier signal
    "confidence":        str,   # "high" | "medium" | "low"
    "retrieval_queries": list,  # query dicts compatible with decomposer output format
}

Confidence gates query count:
  high   → 2–3 tightly scoped section-specific queries
  medium → 4–6 broader concept queries
  low    → empty retrieval_queries (decomposer-only; hypothesis used for verification only)

Public functions
----------------
generate_hypothesis(situation_text, entity_map) -> dict
merge_queries(decompose_queries, hypothesis) -> list[dict]
"""

import importlib.util as _ilu
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py (avoids config/ package shadow)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

ANTHROPIC_API_KEY: str = _cfg.ANTHROPIC_API_KEY
FAST_MODEL: str        = _cfg.FAST_MODEL   # claude-haiku

_KEY_VALID = bool(ANTHROPIC_API_KEY) and ANTHROPIC_API_KEY not in (
    "", "your_key_here", "sk-placeholder", "REPLACE_ME"
)

# ---------------------------------------------------------------------------
# Haiku system prompt
# ---------------------------------------------------------------------------
_HYPOTHESIS_SYSTEM = """\
You are a senior Indian income-tax advisor with encyclopedic knowledge of the
Income Tax Act 1961, Finance Acts, IT Rules 1962, and CBDT circulars.

TASK:
Given a user's tax situation and their known attributes (regime, income type,
residential status), do the following IN ORDER:

1. IDENTIFY INTENT — one sentence describing what the user is really asking
2. FORM HYPOTHESIS — write a concise 1–3 sentence answer using your knowledge
   of Indian tax law. Be specific: name exact section numbers (e.g. "Section
   6(1A)", "Section 80CCD(1B)"), exact limits (e.g. ₹50,000), and regime
   conditions.
3. LIST EXPECTED SECTIONS — every section number you referenced in the
   hypothesis. Be precise: "6(1A)" not "6", "80CCD1B" not "80CCD".
4. LIST KEYWORDS — 3–6 phrases that would appear in the statutory text of
   those sections. Used for corpus search and verification.
5. RATE CONFIDENCE — how certain are you that your expected sections are
   correct?
     high   = you are certain of the section numbers
     medium = you know the topic but are uncertain of exact section numbers
     low    = the situation is unclear or outside standard IT Act coverage
6. WRITE RETRIEVAL QUERIES — section-number-first search strings for a
   BM25 + dense retrieval system. One per expected section. Format:
   "Section <number> <key phrase> <limit/condition>".
   Always include the section number literally in the query string.
   For confidence=low, output an empty list.

CRITICAL RULES:
- Regime awareness: if regime=new, do NOT include 80C, 80D, 80CCD1B, 24b,
  10(13A) in expected_sections
- Regime awareness: if regime=old, do NOT include 115BAC, 87A as primary sections
- If residential_status involves NRI/RNOR/abroad signals, ALWAYS include
  Section 6(1) and Section 6(1A) in expected_sections
- Do NOT invent sections. If unsure, lower confidence to "medium" or "low"

OUTPUT FORMAT — respond with ONLY valid JSON, no markdown fences:
{
  "intent":            "<one sentence>",
  "hypothesis":        "<1–3 sentence answer with section numbers>",
  "expected_sections": ["6(1)", "6(1A)"],
  "keywords":          ["deemed resident", "120 days", "Indian citizen abroad"],
  "confidence":        "high",
  "retrieval_queries": [
    "Section 6(1) residential status determination 182 days India visit",
    "Section 6(1A) deemed resident Indian citizen income exceeds 15 lakh 120 days"
  ]
}
"""


# ---------------------------------------------------------------------------
# Haiku call
# ---------------------------------------------------------------------------

def _call_haiku(situation_text: str, entity_map: dict) -> Optional[dict]:
    """Call Haiku and parse the hypothesis JSON. Returns None on any failure."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        known = {k: v for k, v in entity_map.items() if v is not None}
        user_msg = (
            f"Situation: {situation_text}\n\n"
            f"Known attributes: {json.dumps(known, ensure_ascii=False)}\n\n"
            "Form your hypothesis and retrieval queries."
        )

        msg = client.messages.create(
            model=FAST_MODEL,
            max_tokens=600,
            system=_HYPOTHESIS_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        raw = msg.content[0].text.strip()
        # Strip accidental markdown fences
        raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'```\s*$',          '', raw, flags=re.MULTILINE)
        return json.loads(raw.strip())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Fallback — rule-based hypothesis when Haiku is unavailable
# ---------------------------------------------------------------------------

def _fallback(situation_text: str, entity_map: dict) -> dict:
    """Minimal rule-based fallback. Confidence is always 'low'."""
    low         = situation_text.lower()
    regime      = entity_map.get("tax_regime", "") or ""
    res_status  = entity_map.get("residential_status", "") or ""
    income_type = entity_map.get("income_type", "") or ""

    expected = []
    queries  = []
    keywords = []

    # NRI / residential status signals
    if res_status in ("nri", "nri_test", "rnor") or any(
        kw in low for kw in ("nri", "dubai", "abroad", "non-resident", "rnor", "foreign")
    ):
        expected += ["6(1)", "6(1A)"]
        queries  += [
            "Section 6(1) residential status 182 days India visit",
            "Section 6(1A) deemed resident Indian citizen 120 days income 15 lakh",
        ]
        keywords += ["deemed resident", "120 days", "RNOR"]

    # Salaried
    if income_type == "salaried" or "salaried" in low:
        expected.append("16ia")
        queries.append("Section 16(ia) standard deduction salaried 50000 75000")
        keywords.append("standard deduction")

    # Business
    if income_type == "business" or any(kw in low for kw in ("turnover", "shop", "44ad")):
        expected += ["44AD", "44AB"]
        queries  += [
            "Section 44AD presumptive taxation business turnover digital",
            "Section 44AB tax audit threshold",
        ]

    return {
        "intent":            "Determine applicable tax provisions",
        "hypothesis":        "Applicable sections depend on the situation details.",
        "expected_sections": expected,
        "keywords":          keywords,
        "confidence":        "low",
        "retrieval_queries": queries,
    }


# ---------------------------------------------------------------------------
# Query format normalisation
# ---------------------------------------------------------------------------

def _queries_to_dicts(queries: List[str], section_hints: List[str]) -> List[dict]:
    """
    Convert hypothesis retrieval_queries (plain strings) to the same dict
    format used by decomposer.py:
        {"query": str, "type": "tangible", "section_hint": str}
    """
    result = []
    for i, q in enumerate(queries):
        hint = section_hints[i] if i < len(section_hints) else ""
        result.append({
            "query":        q,
            "type":         "tangible",
            "section_hint": hint,
        })
    return result


def _normalise_hint(s: str) -> str:
    """Normalise a section hint for dedup comparison."""
    return re.sub(r"[^a-z0-9]", "", s.lower()) if s else ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_hypothesis(situation_text: str, entity_map: dict) -> dict:
    """
    Generate a hypothesis dict for the given situation.

    Parameters
    ----------
    situation_text : str  — raw user situation (post-clarification)
    entity_map     : dict — resolved blocking dimensions

    Returns
    -------
    dict with keys: intent, hypothesis, expected_sections, keywords,
                    confidence, retrieval_queries (list of query dicts)
    """
    if _KEY_VALID:
        raw = _call_haiku(situation_text, entity_map)
        if raw and isinstance(raw, dict):
            # Convert raw query strings to decomposer-compatible dicts
            raw_queries  = raw.get("retrieval_queries", [])
            expected     = raw.get("expected_sections", [])
            raw["retrieval_queries"] = _queries_to_dicts(raw_queries, expected)
            return raw

    # Fallback
    fb = _fallback(situation_text, entity_map)
    fb["retrieval_queries"] = _queries_to_dicts(
        fb["retrieval_queries"], fb["expected_sections"]
    )
    return fb


def merge_queries(decompose_queries: List[dict], hypothesis: dict) -> List[dict]:
    """
    Merge decomposer sub-queries and hypothesis retrieval_queries,
    deduplicating by normalised section_hint.

    Decomposer queries come first (they have step-back variants and
    intangible queries that the hypothesis doesn't produce).
    Hypothesis queries are appended only when their section_hint is not
    already covered by the decomposer output.

    Parameters
    ----------
    decompose_queries : list[dict]  — output of decompose()
    hypothesis        : dict        — output of generate_hypothesis()

    Returns
    -------
    list[dict] — merged, deduplicated query list
    """
    merged = list(decompose_queries)  # start with decomposer queries

    # Build set of hints already covered
    covered_hints = {
        _normalise_hint(sq.get("section_hint", ""))
        for sq in decompose_queries
        if sq.get("section_hint")
    }

    # For low-confidence hypothesis, skip appending (decomposer is the signal)
    if hypothesis.get("confidence") == "low":
        return merged

    for hq in hypothesis.get("retrieval_queries", []):
        hint = _normalise_hint(hq.get("section_hint", ""))
        if hint and hint in covered_hints:
            continue   # decomposer already covers this section
        merged.append(hq)
        if hint:
            covered_hints.add(hint)

    return merged
