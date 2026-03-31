"""
retrieval/decomposer.py — Haiku-powered query decomposer
=========================================================
Takes a user situation string and entity map, calls Claude Haiku to produce
3–5 focused sub-queries for retrieval.

Each sub-query has three fields
--------------------------------
  query        : str   — the retrieval search string
  type         : str   — "tangible" | "intangible"
  section_hint : str   — likely section number(s), or "" if unknown

Types
-----
  tangible    — has a direct, lookup-style answer in a single Act section
                (e.g. "What is the 80C deduction limit?", "Standard deduction
                amount under Section 16(ia)?").  These benefit most from BM25
                + dense retrieval against the indexed chunks.

  intangible  — requires reasoning *across* multiple retrieved facts to
                compute or compare an answer. No single section settles it.
                Examples:
                  • "Should I choose old or new tax regime?" — requires
                    computing tax under both regimes and comparing net amounts.
                  • "Is presumptive taxation better for me?" — requires
                    eligibility check AND slab computation.
                  • "What is my net taxable income after all deductions?" —
                    aggregation across multiple sections.
                Intangible sub-queries widen retrieval by pulling in
                comparative / overview chunks.

Step-back queries
-----------------
For every tangible sub-query the decomposer also generates one abstract
step-back version (e.g. "What are the rules for Section 80C deductions?" →
step-back: "What is the overall Chapter VI-A deduction framework?").
Step-backs are appended to the output list with the same type="tangible"
so that hybrid_search can use them to retrieve broader context chunks.

Public function
---------------
decompose(situation_text, entity_map) -> list[dict]
    Returns a flat list of sub-query dicts:
    [
        {"query": "...", "type": "tangible",    "section_hint": "80C"},
        {"query": "...", "type": "tangible",    "section_hint": "80C",
         "step_back": True},
        {"query": "...", "type": "intangible",  "section_hint": ""},
        ...
    ]
    On Haiku error: returns a minimal rule-based fallback list.
"""

import importlib.util as _ilu
import json
import re
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py (avoids config/ package shadow)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

ANTHROPIC_API_KEY: str = _cfg.ANTHROPIC_API_KEY
FAST_MODEL: str        = _cfg.FAST_MODEL

_KEY_VALID = bool(ANTHROPIC_API_KEY) and ANTHROPIC_API_KEY not in (
    "", "your_key_here", "sk-placeholder", "REPLACE_ME"
)

# ---------------------------------------------------------------------------
# Haiku system prompt
# ---------------------------------------------------------------------------
_DECOMPOSE_SYSTEM = """\
You are an expert Indian income-tax retrieval assistant. Your job is to break
a user's tax situation into focused sub-queries that can be sent to a legal
document retrieval system (indexed chunks of the Income Tax Act, Finance Acts,
IT Rules, and CBDT circulars).

DEFINITIONS — read carefully, these are critical:

  TANGIBLE sub-query
    A question whose answer lives in a SINGLE section of the Act or Rules.
    It is a direct lookup — the retrieved chunk will contain the answer.
    Examples:
      • "80C deduction limit PPF ELSS"
      • "Standard deduction Section 16(ia) salaried"
      • "Section 44ADA presumptive income limit professionals"
      • "NPS self-contribution Section 80CCD(1B) additional deduction"
    Rule: if you can name the likely section number, it is tangible.

  INTANGIBLE sub-query
    A question that CANNOT be answered from a single section — it requires
    reasoning ACROSS multiple retrieved facts, comparing scenarios, or
    computing an aggregate.
    Examples:
      • "Old regime vs new regime net tax comparison salaried 15L"
      • "Is presumptive taxation more beneficial than regular assessment?"
      • "Net taxable income after all deductions PPF NPS home loan"
      • "Which regime is more efficient for salaried with PPF and NPS?"
    Rule: if the answer requires COMBINING information from 2+ sections or
    COMPUTING a comparison, it is intangible.

  STEP-BACK query
    For each tangible sub-query, also create one abstract version that widens
    the retrieval surface. Strip specifics and ask for the conceptual framework.
    Example: "80C limit for PPF" → step-back: "Chapter VI-A deduction overview"

TASK:
Given the user situation and their known blocking dimensions (tax regime, income
type, residential status), generate 3–5 sub-queries PLUS one step-back per
tangible query.

RULES:
1. Every comparison question ("old vs new", "which regime", "better option") is
   ALWAYS intangible — mark it accordingly.
2. Every aggregate / "total deduction" / "net tax" question is ALWAYS intangible.
3. All other specific section lookups are tangible.
4. Do NOT include conversational filler in queries — use dense keyword phrases.
5. Include relevant section numbers in queries when known (80C, 80CCD1B, 24b, …).

OUTPUT FORMAT — respond with ONLY valid JSON, no markdown fences:
{
  "sub_queries": [
    {
      "query": "<dense keyword search phrase>",
      "type": "tangible" | "intangible",
      "section_hint": "<section number(s) or empty string>",
      "step_back": "<abstract version of this query, or null if intangible>"
    }
  ]
}
"""


def _call_haiku(situation_text: str, entity_map: dict) -> Optional[list]:
    """Call Haiku and parse the sub-query JSON. Returns None on any failure."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        known = {k: v for k, v in entity_map.items() if v is not None}
        user_msg = (
            f"Situation: {situation_text}\n\n"
            f"Known dimensions: {json.dumps(known, ensure_ascii=False)}\n\n"
            "Decompose into sub-queries following the system instructions."
        )

        msg = client.messages.create(
            model=FAST_MODEL,
            max_tokens=512,
            system=_DECOMPOSE_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        raw = msg.content[0].text.strip()
        # Strip accidental markdown fences
        raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'```\s*$',          '', raw, flags=re.MULTILINE)
        parsed = json.loads(raw.strip())
        return parsed.get("sub_queries", [])
    except Exception:
        return None


def _flatten(sub_queries: list) -> list:
    """
    Convert the raw Haiku output into the flat list format.
    For every tangible query that has a step_back, append the step-back
    as a separate dict (type="tangible", step_back=True).
    """
    result = []
    for sq in sub_queries:
        query       = str(sq.get("query", "")).strip()
        qtype       = sq.get("type", "tangible")
        section     = str(sq.get("section_hint", "")).strip()
        step_back_q = sq.get("step_back")

        if not query:
            continue

        # Normalise type
        if qtype not in ("tangible", "intangible"):
            qtype = "tangible"

        result.append({
            "query":        query,
            "type":         qtype,
            "section_hint": section,
        })

        # Append step-back as a separate entry if present and non-null
        if qtype == "tangible" and step_back_q and str(step_back_q).strip():
            result.append({
                "query":        str(step_back_q).strip(),
                "type":         "tangible",
                "section_hint": section,
                "step_back":    True,
            })

    return result


def _fallback(situation_text: str, entity_map: dict) -> list:
    """
    Rule-based fallback when Haiku is unavailable or errors out.
    Produces minimal but valid sub-queries based on known entity values.
    """
    queries = []
    regime      = entity_map.get("tax_regime")
    income_type = entity_map.get("income_type")

    # Generic broad queries always useful
    queries.append({
        "query":        f"income tax deductions {income_type or 'general'} {regime or ''} regime",
        "type":         "tangible",
        "section_hint": "",
    })
    queries.append({
        "query":        "Chapter VI-A deduction overview",
        "type":         "tangible",
        "section_hint": "",
    })

    # Regime comparison if ambiguous or not specified
    if regime in (None, "ambiguous"):
        queries.append({
            "query":        "old regime vs new regime comparison salaried",
            "type":         "intangible",
            "section_hint": "115BAC",
        })
    else:
        queries.append({
            "query":        f"income tax computation {regime} regime slab rates",
            "type":         "tangible",
            "section_hint": "115BAC" if regime == "new" else "",
        })

    # Keyword-triggered specifics
    low = situation_text.lower()
    if "nps" in low or "80ccd" in low:
        queries.append({
            "query":        "NPS self contribution 80CCD 1B additional deduction",
            "type":         "tangible",
            "section_hint": "80CCD1B",
        })
    if "80c" in low or "ppf" in low or "elss" in low:
        queries.append({
            "query":        "80C PPF ELSS deduction limit",
            "type":         "tangible",
            "section_hint": "80C",
        })

    return queries


# ---------------------------------------------------------------------------
# Known-section injection — guaranteed coverage for high-value sections
# that Haiku consistently misses.
# ---------------------------------------------------------------------------

def _inject_known_sections(
    sub_queries: list, situation_text: str, entity_map: dict
) -> list:
    """
    Post-process the Haiku (or fallback) sub-query list by appending
    hard-coded sub-queries for sections that LLM decomposers routinely omit.

    Rules are keyed on income_type, residential_status, and keyword signals
    found in situation_text.  Existing section_hints are checked first to
    avoid duplicating a query that Haiku already generated.
    """
    existing_hints = {
        _normalise_hint(sq.get("section_hint", "")) for sq in sub_queries
    }

    def _already_present(sec: str) -> bool:
        return _normalise_hint(sec) in existing_hints

    def _add(query: str, section_hint: str, qtype: str = "tangible") -> None:
        if _already_present(section_hint):
            return
        sub_queries.append({
            "query":        query,
            "type":         qtype,
            "section_hint": section_hint,
        })
        existing_hints.add(_normalise_hint(section_hint))

    low           = situation_text.lower()
    income_type   = entity_map.get("income_type", "") or ""
    res_status    = entity_map.get("residential_status", "") or ""
    regime        = entity_map.get("tax_regime", "") or ""

    # ------------------------------------------------------------------
    # 1. Freelance / professional — Section 139 filing obligation
    #    44ADA presumptive professionals always have a filing obligation.
    # ------------------------------------------------------------------
    if income_type in ("freelance", "professional") or any(
        kw in low for kw in ("freelance", "consultant", "professional", "44ada")
    ):
        _add(
            "Section 139 income tax return filing obligation above basic exemption limit",
            "139",
        )
        _add(
            "Section 44ADA presumptive taxation professional receipts 50 percent income",
            "44ADA",
        )

    # ------------------------------------------------------------------
    # 2. Salaried — standard deduction Section 16(ia)
    # ------------------------------------------------------------------
    if income_type == "salaried" or "salaried" in low:
        _add(
            "Section 16(ia) standard deduction salaried employee 50000 75000",
            "16ia",
        )

    # ------------------------------------------------------------------
    # 3. NPS self-contribution Section 80CCD(1B) — NOT available in new regime
    # ------------------------------------------------------------------
    if regime != "new" and any(kw in low for kw in ("nps", "80ccd", "national pension")):
        _add(
            "Section 80CCD(1B) NPS self-contribution additional deduction 50000 outside 80CCE",
            "80CCD1B",
        )

    # ------------------------------------------------------------------
    # 4. Employer NPS — Section 80CCD(2) allowed even in new regime
    # ------------------------------------------------------------------
    if any(kw in low for kw in ("employer nps", "80ccd2", "80ccd(2)", "employer")) and any(
        kw in low for kw in ("nps", "national pension")
    ):
        _add(
            "Section 80CCD(2) employer NPS contribution deduction new regime allowed 14 percent",
            "80CCD2",
        )

    # ------------------------------------------------------------------
    # 5. Home loan interest — Section 24(b) — NOT available in new regime
    # ------------------------------------------------------------------
    if regime != "new" and any(kw in low for kw in ("home loan", "housing loan", "interest on loan", "24b", "24(b)")):
        _add(
            "Section 24(b) interest on home loan self-occupied property deduction 2 lakh cap",
            "24b",
        )

    # ------------------------------------------------------------------
    # 6. New regime slab + rebate — Sections 115BAC and 87A
    # ------------------------------------------------------------------
    if regime == "new" or any(kw in low for kw in ("new regime", "115bac")):
        _add(
            "Section 115BAC new tax regime slab rates FY 2025-26",
            "115BAC",
        )
        _add(
            "Section 87A tax rebate new regime income up to 12 lakh tax-free",
            "87A",
        )

    # ------------------------------------------------------------------
    # 7. HRA exemption — Section 10(13A)
    # ------------------------------------------------------------------
    if any(kw in low for kw in ("hra", "house rent allowance", "rent allowance")):
        _add(
            "Section 10(13A) HRA exemption calculation metro city 50 percent basic",
            "10(13A)",
        )

    # ------------------------------------------------------------------
    # 8. Capital gains — Sections 112A (equity) and 50AA (debt funds)
    # ------------------------------------------------------------------
    if any(kw in low for kw in ("capital gain", "mutual fund", "equity fund", "debt fund")):
        _add(
            "Section 112A LTCG listed equity mutual fund 1.25 lakh exemption 12.5 percent",
            "112A",
        )
        _add(
            "Section 50AA specified mutual fund debt fund tax slab rate",
            "50AA",
        )

    # ------------------------------------------------------------------
    # 9. Senior citizen interest income — 80TTB vs 80TTA
    # ------------------------------------------------------------------
    if res_status in ("resident_senior_citizen", "senior_citizen") or any(
        kw in low for kw in ("senior citizen", "80ttb", "fixed deposit", "fd interest")
    ):
        _add(
            "Section 80TTB interest income deduction senior citizen 50000 fixed deposit savings",
            "80TTB",
        )
        _add(
            "Section 194A TDS threshold senior citizen interest income bank",
            "194A",
        )

    # ------------------------------------------------------------------
    # 10. Business audit threshold — Sections 44AD and 44AB
    # ------------------------------------------------------------------
    if income_type == "business" or any(
        kw in low for kw in ("turnover", "44ad", "44ab", "retail", "shop", "audit")
    ):
        _add(
            "Section 44AD presumptive taxation business turnover digital transactions 3 crore",
            "44AD",
        )
        _add(
            "Section 44AB tax audit threshold turnover 10 crore digital receipts",
            "44AB",
        )
        _add(
            "Section 32 depreciation machinery plant equipment",
            "32",
        )

    # ------------------------------------------------------------------
    # 11. Rent paid without HRA — Section 80GG
    # ------------------------------------------------------------------
    if any(kw in low for kw in ("80gg", "rent paid", "no hra", "not receive hra")):
        _add(
            "Section 80GG rent paid deduction no HRA 5000 per month limit Form 10BA",
            "80GG",
        )

    # ------------------------------------------------------------------
    # 12. NRI / residential status — Sections 6(1) and 6(1A)
    # ------------------------------------------------------------------
    if res_status in ("nri", "nri_test", "rnor") or any(
        kw in low for kw in ("nri", "non-resident", "rnor", "dubai", "abroad", "foreign")
    ):
        _add(
            "Section 6(1) residential status determination 182 days 60 days India visit",
            "6(1)",
        )
        _add(
            "Section 6(1A) deemed resident Indian citizen income exceeds 15 lakh 120 days",
            "6(1A)",
        )

    return sub_queries


def _normalise_hint(s: str) -> str:
    """Normalise a section hint for dedup comparison."""
    return re.sub(r"[^a-z0-9]", "", s.lower()) if s else ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def decompose(situation_text: str, entity_map: dict) -> list:
    """
    Decompose a tax situation into 3–5 retrieval sub-queries.

    Parameters
    ----------
    situation_text : str   — raw user situation (post-clarification)
    entity_map     : dict  — at minimum the three blocking dims, may include
                             non-blocking dims already extracted

    Returns
    -------
    list of dicts, each with keys: query, type, section_hint.
    Tangible queries optionally have a step_back peer in the list.
    """
    if _KEY_VALID:
        raw = _call_haiku(situation_text, entity_map)
        if raw:
            flat = _flatten(raw)
            if flat:
                return _inject_known_sections(flat, situation_text, entity_map)

    # Fall back to rule-based if no valid API key or Haiku failed
    flat = _fallback(situation_text, entity_map)
    return _inject_known_sections(flat, situation_text, entity_map)
