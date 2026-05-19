"""
reasoning/reasoning_agent.py — Chain-of-thought Sonnet agent for intangible questions
======================================================================================
Handles questions that require reasoning *across* multiple retrieved facts —
regime comparisons, aggregate computations, eligibility decisions, etc.

The agent shows full numerical working step by step, states law outcomes
(never financial advice), and flags explicitly when context is insufficient.

CRITICAL safety property
------------------------
If no chunks are retrieved (ranked is empty), the agent returns a fixed
insufficiency message WITHOUT making any LLM call. An LLM call on empty
context risks generating from model memory — which may be wrong, outdated,
or confidently incorrect. The pre-check eliminates this risk entirely.

Public function
---------------
reason(
    situation_text,   # original user situation
    entity_map,       # resolved dims
    ranked_chunks,    # reranker output — MAY BE EMPTY LIST
    chunks_store,     # full chunk store for metadata lookup
    sub_queries,      # decomposer sub-queries (intangible ones)
) -> {"reasoning": str, "conclusion": str, "citations": list[str]}
"""

import importlib.util as _ilu
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

ANTHROPIC_API_KEY: str = _cfg.ANTHROPIC_API_KEY
SYNTHESIS_MODEL: str   = _cfg.SYNTHESIS_MODEL   # claude-sonnet-4-6

_KEY_VALID = bool(ANTHROPIC_API_KEY) and ANTHROPIC_API_KEY not in (
    "", "your_key_here", "sk-placeholder", "REPLACE_ME"
)

# Phrases that count as an insufficiency signal
_INSUFFICIENT_PHRASES = [
    "insufficient", "not enough", "cannot determine", "unable to", "not found"
]

# ---------------------------------------------------------------------------
# System prompt — base (no regime logic; regime prepended per-call)
# ---------------------------------------------------------------------------
_REASON_BASE = """\
You are a precise Indian income-tax reasoning assistant. Your role is to answer
questions that require REASONING ACROSS multiple legal provisions — comparisons,
computations, eligibility decisions, and aggregations.

CHAIN-OF-THOUGHT PROTOCOL:
Work through the problem step by step. Number each step. Show all arithmetic.

CRITICAL RULES:

1. NUMERICAL WORKING REQUIRED.
   For any computation (tax liability, deduction totals, net income), show the
   numbers explicitly:
   Example: "Step 3: Tax on ₹12L under old regime slabs = ₹1,12,500"
   Never give a conclusion without showing the arithmetic that produces it.

2. LAW OUTCOMES — NOT FINANCIAL ADVICE.
   State what the law allows or requires. Do not say "you should choose",
   "I recommend", "you must go with", "the better option is".
   Say instead: "Under Section 115BAC the net tax liability would be X;
   under the old regime with deductions it would be Y."

3. GROUNDING ONLY.
   Use ONLY the context chunks provided. If a provision needed for the
   computation is not present in the context, say:
   "The context does not contain [section/provision] — this step cannot be
   completed from the retrieved evidence."

4. EMPTY OR INSUFFICIENT CONTEXT.
   If the provided context chunks are empty or contain no provisions relevant
   to the question, state:
   "Insufficient context — the retrieved chunks do not contain enough
   information to answer this question. Please verify with the full Act text."
   Do not attempt to answer from general knowledge.

5. SECTION CITATIONS.
   Every law-statement must cite the relevant section number.
   e.g. "Section 80C allows up to ₹1.5L" NOT "PPF is deductible".

6. OUTPUT STRUCTURE:
   REASONING: <numbered steps with arithmetic>
   CONCLUSION: <one-paragraph statement of law outcome — no advice>
"""

_NEW_REGIME_CONSTRAINT = """\
CRITICAL — NEW TAX REGIME (Section 115BAC):
This user has chosen the NEW TAX REGIME. The following deduction sections \
are ABOLISHED under Section 115BAC and MUST NOT be treated as available \
under any circumstances:

  80C, 80CCC, 80CCD(1), 80CCD(1B), 80D, 80DD, 80DDB, 80E, 80EE, 80EEA,
  80EEB, 80G, 80GG, 80GGB, 80GGC, 80TTA, 80TTB,
  24(b) home-loan interest, 10(13A) HRA, 10(5) LTA.

This prohibition applies even if a context chunk contains the text of one \
of these sections or calls them by another name. In your numbered steps, \
do NOT compute deductions using any of the above. If the user mentions \
PPF or LIC investments, explicitly state those yield NO deduction under \
the new regime.

HEADING RULE: Do NOT put an abolished section name (80C, 80D, etc.) in a \
bold step heading on its own line (e.g. **Step 3: Section 80C — PPF**). \
Instead name the step by the investment topic (e.g. **Step 3: PPF and LIC \
investments**) and state the exclusion in the body of that step.

Sections ALLOWED: 80CCD(2) employer NPS, Section 16(ia) standard deduction \
₹75,000, Section 87A rebate.

"""

_OLD_REGIME_CONSTRAINT = """\
CRITICAL — OLD TAX REGIME:
This user is on the OLD TAX REGIME. Do NOT present Section 115BAC slab \
rates or new-regime-specific rules as the applicable computation path.

"""


def _build_system_prompt(regime: str) -> str:
    """Return the full system prompt with the regime constraint at position zero."""
    if regime == "new":
        return _NEW_REGIME_CONSTRAINT + _REASON_BASE
    elif regime == "old":
        return _OLD_REGIME_CONSTRAINT + _REASON_BASE
    return _REASON_BASE

# ---------------------------------------------------------------------------
# Context builder (reused from tangible_synth pattern)
# ---------------------------------------------------------------------------
def _build_context(ranked_chunks: List[dict], chunks_store: Dict) -> str:
    parts = []
    for i, rc in enumerate(ranked_chunks, 1):
        cid    = rc.get("chunk_id", "")
        chunk  = chunks_store.get(cid, rc)
        title  = chunk.get("section_title", rc.get("section_title", ""))
        doc    = chunk.get("doc_id",        rc.get("doc_id", ""))
        text   = chunk.get("text",          rc.get("text", ""))
        header = chunk.get("context_header", rc.get("context_header", ""))
        parts.append(
            f"[CHUNK {i} | {title} | {doc}]\n{header}\n{text[:1200]}"
        )
    return "\n\n---\n\n".join(parts)


def _extract_citations(text: str) -> List[str]:
    found = []
    for pat in [
        r'\b(?:Section|section|Sec\.)\s*(\d+[A-Za-z]{0,5}(?:\([^)]{1,10}\))?)',
        r'\b(\d{2,3}[A-Z]{1,5}(?:\([^)]{1,10}\))?)\b',
    ]:
        found.extend(re.findall(pat, text))
    seen, result = set(), []
    for s in found:
        if s not in seen:
            seen.add(s)
            result.append(s)
    return result


def _call_sonnet(user_msg: str, regime: str = "", verification: dict = None) -> str:
    """Call Sonnet with up to 3 retries on 529 overloaded errors."""
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    system_prompt = _build_system_prompt(regime)
    if verification:
        validated   = verification["summary"].get("validated", [])
        weak        = verification["summary"].get("weak_match", [])
        unvalidated = verification["summary"].get("unvalidated", [])
        cov         = verification.get("coverage", 1.0)
        system_prompt += (
            f"\n\nEPISTEMIC VERIFICATION (pre-computed):\n"
            f"  Validated sections (high confidence): {validated or 'none'}\n"
            f"  Weak-match sections (use cautiously): {weak or 'none'}\n"
            f"  Unvalidated sections (flag uncertainty): {unvalidated or 'none'}\n"
            f"  Coverage score: {cov:.2f}\n"
            f"When citing sections in the unvalidated list, explicitly note that the "
            f"statutory text was not retrieved and the user should verify independently."
        )
    last_exc = None
    for attempt in range(3):
        try:
            msg = client.messages.create(
                model=SYNTHESIS_MODEL,
                max_tokens=1500,
                temperature=0,
                system=system_prompt,
                messages=[{"role": "user", "content": user_msg}],
            )
            return msg.content[0].text.strip()
        except anthropic.APIStatusError as e:
            last_exc = e
            if e.status_code == 529 and attempt < 2:
                time.sleep(10 * (attempt + 1))
                continue
            raise
    raise last_exc


def _parse_response(raw: str) -> tuple:
    """
    Split raw Sonnet output into (reasoning, conclusion).
    Looks for REASONING: and CONCLUSION: markers.
    Falls back to using the full text as reasoning if markers missing.
    """
    reasoning_match   = re.search(r'REASONING\s*:\s*(.*?)(?=CONCLUSION\s*:|$)',
                                   raw, re.DOTALL | re.IGNORECASE)
    conclusion_match  = re.search(r'CONCLUSION\s*:\s*(.*?)$',
                                   raw, re.DOTALL | re.IGNORECASE)

    reasoning  = reasoning_match.group(1).strip()  if reasoning_match  else raw.strip()
    conclusion = conclusion_match.group(1).strip() if conclusion_match else ""
    return reasoning, conclusion


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def reason(
    situation_text: str,
    entity_map: Dict,
    ranked_chunks: List[dict],
    chunks_store: Dict,
    sub_queries: List[dict],
    verification: Dict = None,
) -> Dict:
    """
    Chain-of-thought reasoning for intangible questions.

    Parameters
    ----------
    situation_text : str  — original user situation
    entity_map     : dict — resolved dims (tax_regime required)
    ranked_chunks  : list — reranker output; MAY BE EMPTY
    chunks_store   : dict — full chunk store
    sub_queries    : list — intangible sub-queries from decomposer

    Returns
    -------
    {
        "reasoning":   str,        — numbered chain-of-thought steps
        "conclusion":  str,        — one-paragraph law-outcome statement
        "citations":   list[str],  — section numbers extracted
    }
    """
    # ------------------------------------------------------------------
    # SAFETY PRE-CHECK: empty context → fixed insufficiency message.
    # No LLM call. No hallucination risk.
    # ------------------------------------------------------------------
    if not ranked_chunks:
        msg = (
            "Insufficient context — no chunks were retrieved for this query. "
            "Unable to perform reasoning without retrieved legal evidence. "
            "Cannot determine the answer from the available context."
        )
        return {"reasoning": msg, "conclusion": "", "citations": []}

    if not _KEY_VALID:
        return _fallback(situation_text, entity_map, ranked_chunks, chunks_store)

    regime   = entity_map.get("tax_regime", "unknown")
    income   = entity_map.get("income_type", "unknown")
    res_stat = entity_map.get("residential_status", "unknown")

    context_str   = _build_context(ranked_chunks, chunks_store)
    query_summary = "; ".join(
        sq.get("query", "") for sq in sub_queries if sq.get("query")
    )

    user_msg = (
        f"USER SITUATION:\n{situation_text}\n\n"
        f"ENTITY MAP:\n"
        f"  tax_regime: {regime}\n"
        f"  income_type: {income}\n"
        f"  residential_status: {res_stat}\n\n"
        f"QUESTION(S) TO REASON ABOUT: {query_summary}\n\n"
        f"CONTEXT CHUNKS (legal evidence — use ONLY these):\n\n"
        f"{context_str}\n\n"
        "Work through this step by step, showing all numerical calculations. "
        "Follow the REASONING / CONCLUSION structure exactly."
    )

    try:
        raw = _call_sonnet(user_msg, regime=regime, verification=verification)
    except Exception as e:
        return _fallback(situation_text, entity_map, ranked_chunks, chunks_store,
                         error=str(e))

    reasoning, conclusion = _parse_response(raw)
    citations = _extract_citations(reasoning + " " + conclusion)

    return {
        "reasoning":  reasoning,
        "conclusion": conclusion,
        "citations":  citations,
    }


def _fallback(
    situation_text: str,
    entity_map: Dict,
    ranked_chunks: List[dict],
    chunks_store: Dict,
    error: Optional[str] = None,
) -> Dict:
    """Minimal fallback when Sonnet is unavailable."""
    regime = entity_map.get("tax_regime", "unknown")
    lines  = []
    if error:
        lines.append(f"[Reasoning unavailable: {error}]")
    lines.append(
        f"Step 1: Identified tax regime as '{regime}' from entity map.\n"
        f"Step 2: Retrieved {len(ranked_chunks)} context chunks.\n"
        f"Step 3: Insufficient context to complete numerical working — "
        f"Sonnet synthesis was not available."
    )
    reasoning = "\n".join(lines)
    return {
        "reasoning":  reasoning,
        "conclusion": "Cannot determine — reasoning engine unavailable.",
        "citations":  [],
    }
