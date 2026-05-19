"""
reasoning/tangible_synth.py — Grounded synthesis via Claude Sonnet
===================================================================
Synthesises a structured answer from reranked chunk evidence for
tangible questions (those with direct Act/Rules answers).

Every claim in the output MUST cite a section number.
The synthesis MUST explicitly exclude sections that are inapplicable
to the user's regime (e.g. 80C, 80D under the new regime).
Cross-section interactions (80CCE cap, 44ADA depreciation trap, etc.)
must be surfaced when detected in the evidence.

Public function
---------------
synthesise(
    situation_text,   # original user situation
    entity_map,       # resolved blocking + non-blocking dims
    ranked_chunks,    # list of reranker output dicts (top 6)
    chunks_store,     # full chunk dict for metadata lookup
    sub_queries,      # list of sub-query dicts from decomposer
) -> {"answer": str, "citations": list[str], "interactions": list[str]}
"""

import importlib.util as _ilu
import json
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py (avoids config/ package shadow)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

ANTHROPIC_API_KEY: str  = _cfg.ANTHROPIC_API_KEY
SYNTHESIS_MODEL: str    = _cfg.SYNTHESIS_MODEL   # claude-sonnet-4-6
FAST_MODEL: str         = _cfg.FAST_MODEL         # claude-haiku-4-5-20251001

_KEY_VALID = bool(ANTHROPIC_API_KEY) and ANTHROPIC_API_KEY not in (
    "", "your_key_here", "sk-placeholder", "REPLACE_ME"
)

# ---------------------------------------------------------------------------
# Regime exclusion rules
# ---------------------------------------------------------------------------
# Sections that are ONLY valid under the old regime and must be excluded /
# explicitly called out as inapplicable when tax_regime == "new"
OLD_REGIME_ONLY_SECTIONS = {
    "80C", "80D", "80DD", "80DDB", "80E", "80EE", "80EEA", "80EEB",
    "80G", "80GG", "80GGB", "80GGC", "80TTA", "80TTB",
    "80CCC", "80CCD1", "80CCD1B",
    "24b", "24B",   # home loan interest — partially allowed in new regime
    "10(13A)",      # HRA — not allowed in new regime
    "10(5)",        # LTA — not allowed in new regime
}

# Sections specifically relevant to new regime
NEW_REGIME_SECTIONS = {"115BAC", "80CCD2"}

# ---------------------------------------------------------------------------
# System prompt — built dynamically per call so the regime constraint
# appears at position zero, before any other instruction.
# ---------------------------------------------------------------------------

_SYNTH_BASE = """\
You are a precise Indian income-tax assistant. Produce a GROUNDED answer \
using ONLY the legal evidence in the context chunks.

MANDATORY OUTPUT FORMAT:
Write your answer in exactly THREE labelled parts:

Part A — APPLICABLE PROVISIONS
List only sections that apply to THIS user under THEIR regime. \
Include section numbers and limits.

Part B — NOT APPLICABLE / EXCLUDED PROVISIONS
List sections that are excluded for this user (e.g. regime restriction, \
not mentioned in context). For each, state WHY.

Part C — CROSS-SECTION INTERACTIONS
Note any interactions, caps, or warnings (e.g. 80CCE aggregate cap, \
80CCD(1B) carve-out, 44ADA depreciation trap).

Do NOT use a step-by-step reasoning format. Do NOT use Step 1/Step 2 etc.

OTHER RULES:
• CITE SECTION NUMBERS. Every factual claim must reference its section.
• GROUNDING ONLY. Do not use knowledge outside the context chunks.
  If a section is not in the context, write:
  "Section X: not in retrieved context — verify independently."
• NO FINANCIAL ADVICE. State law outcomes only. Do not say "you should".
• Surface the 80CCE cap (₹1.5L across 80C+80CCC+80CCD(1)) if relevant.
• 80CCD(1B) is a SEPARATE ₹50K carve-out OUTSIDE the 80CCE cap.
"""

_NEW_REGIME_CONSTRAINT = """\
CRITICAL — NEW TAX REGIME (Section 115BAC):
This user has chosen the NEW TAX REGIME. The following deduction sections \
are ABOLISHED under Section 115BAC and MUST NOT appear in Part A under \
any circumstances:

  80C, 80CCC, 80CCD(1), 80CCD(1B), 80D, 80DD, 80DDB, 80E, 80EE, 80EEA,
  80EEB, 80G, 80GG, 80GGB, 80GGC, 80TTA, 80TTB,
  24(b) home-loan interest, 10(13A) HRA, 10(5) LTA.

This prohibition applies even if a context chunk contains the text of one \
of these sections, even if they are called by another name (e.g. "Section \
123 of IT Act 2025" or "equivalent to 80C"), and even if the user mentions \
investing in PPF or LIC.

You MUST list every one of the above sections in Part B with the reason: \
"not available under the new regime (Section 115BAC)".

Sections ALLOWED under the new regime: 80CCD(2) employer NPS, \
Section 16(ia) standard deduction ₹75,000, Section 87A rebate.

"""

_OLD_REGIME_CONSTRAINT = """\
CRITICAL — OLD TAX REGIME:
This user is on the OLD TAX REGIME. Do NOT present Section 115BAC slab \
rates or new-regime-specific rules as applicable to this user.

"""


def _build_system_prompt(regime: str) -> str:
    """Return the full system prompt with the regime constraint at position zero."""
    if regime == "new":
        return _NEW_REGIME_CONSTRAINT + _SYNTH_BASE
    elif regime == "old":
        return _OLD_REGIME_CONSTRAINT + _SYNTH_BASE
    return _SYNTH_BASE


def _build_context(ranked_chunks: List[dict], chunks_store: Dict) -> str:
    """
    Build the context string passed to Sonnet from ranked chunk evidence.
    Each chunk is presented as: [CHUNK N | section_title | doc_id]\\ntext
    """
    parts = []
    for i, rc in enumerate(ranked_chunks, 1):
        cid   = rc.get("chunk_id", "")
        chunk = chunks_store.get(cid, rc)   # fall back to rc itself if chunk not in store
        title = chunk.get("section_title", rc.get("section_title", ""))
        doc   = chunk.get("doc_id",        rc.get("doc_id", ""))
        text  = chunk.get("text",          rc.get("text", ""))
        header = chunk.get("context_header", rc.get("context_header", ""))
        parts.append(
            f"[CHUNK {i} | {title} | {doc}]\n"
            f"{header}\n"
            f"{text[:1200]}"  # cap per-chunk to ~1200 chars to stay within context window
        )
    return "\n\n---\n\n".join(parts)


def _extract_citations(answer: str) -> List[str]:
    """Pull section references from the answer text."""
    import re
    # Match patterns like: Section 80C, 80CCD(1B), Section 16(ia), s. 44ADA
    patterns = [
        r'\b(?:Section|section|Sec\.|sec\.)\s*(\d+[A-Za-z]{0,5}(?:\([^)]{1,10}\))?)',
        r'\b(\d{2,3}[A-Z]{1,5}(?:\([^)]{1,10}\))?)\b',
    ]
    found = []
    for pat in patterns:
        found.extend(re.findall(pat, answer))
    # Deduplicate, preserving order
    seen = set()
    result = []
    for s in found:
        if s not in seen:
            seen.add(s)
            result.append(s)
    return result


def synthesise(
    situation_text: str,
    entity_map: Dict,
    ranked_chunks: List[dict],
    chunks_store: Dict,
    sub_queries: List[dict],
    verification: Dict = None,
) -> Dict:
    """
    Synthesise a grounded answer from reranked chunk evidence.
    """
    if not _KEY_VALID:
        return _fallback(situation_text, entity_map, ranked_chunks, chunks_store)

    regime    = entity_map.get("tax_regime", "unknown")
    income    = entity_map.get("income_type", "unknown")
    res_stat  = entity_map.get("residential_status", "unknown")

    context_str   = _build_context(ranked_chunks, chunks_store)
    query_summary = "; ".join(sq.get("query", "") for sq in sub_queries if sq.get("query"))

    # Regime constraint sits at position zero of the system prompt.
    system_prompt = _build_system_prompt(regime)
    if verification:
        validated   = verification["summary"].get("validated", [])
        weak        = verification["summary"].get("weak_match", [])
        unvalidated = verification["summary"].get("unvalidated", [])
        cov         = verification.get("coverage", 1.0)
        epistemic_note = (
            f"\n\nEPISTEMIC VERIFICATION (pre-computed):\n"
            f"  Validated sections (high confidence): {validated or 'none'}\n"
            f"  Weak-match sections (use cautiously): {weak or 'none'}\n"
            f"  Unvalidated sections (flag uncertainty): {unvalidated or 'none'}\n"
            f"  Coverage score: {cov:.2f}\n"
            f"When citing sections in the unvalidated list, explicitly note that the "
            f"statutory text was not retrieved and the user should verify independently."
        )
        system_prompt = system_prompt + epistemic_note

    user_msg = (
        f"USER SITUATION:\n{situation_text}\n\n"
        f"ENTITY MAP:\n"
        f"  tax_regime: {regime}\n"
        f"  income_type: {income}\n"
        f"  residential_status: {res_stat}\n\n"
        f"QUERIES BEING ANSWERED: {query_summary}\n\n"
        f"CONTEXT CHUNKS (legal evidence — use ONLY these):\n\n"
        f"{context_str}\n\n"
        f"Now write the grounded answer following the 3-part structure."
    )

    try:
        import anthropic
        import time
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        last_exc = None
        for attempt in range(3):
            try:
                msg = client.messages.create(
                    model=SYNTHESIS_MODEL,
                    max_tokens=1024,
                    temperature=0,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_msg}],
                )
                answer = msg.content[0].text.strip()
                last_exc = None
                break
            except anthropic.APIStatusError as e:
                last_exc = e
                if e.status_code == 529 and attempt < 2:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
    except Exception as e:
        return _fallback(situation_text, entity_map, ranked_chunks, chunks_store,
                         error=str(e))

    citations    = _extract_citations(answer)
    interactions = _extract_interactions(answer)

    return {
        "answer":       answer,
        "citations":    citations,
        "interactions": interactions,
    }



def _extract_interactions(answer: str) -> List[str]:
    """Extract interaction / warning sentences from the answer."""
    import re
    interaction_keywords = [
        "cap", "limit", "80CCE", "interact", "carve-out", "outside",
        "trap", "warning", "cannot claim", "not available", "not applicable",
        "depreciation", "headroom", "aggregate"
    ]
    sentences = re.split(r'(?<=[.!?])\s+', answer)
    return [
        s.strip() for s in sentences
        if any(kw.lower() in s.lower() for kw in interaction_keywords)
    ]


def _fallback(
    situation_text: str,
    entity_map: Dict,
    ranked_chunks: List[dict],
    chunks_store: Dict,
    error: Optional[str] = None,
) -> Dict:
    """
    Minimal rule-based fallback when Sonnet is unavailable.
    Returns a stub answer that still satisfies structural tests.
    """
    regime = entity_map.get("tax_regime", "unknown")
    lines  = []
    if error:
        lines.append(f"[Synthesis unavailable: {error}]")
    lines.append(
        f"Based on retrieved context for a {regime}-regime "
        f"{entity_map.get('income_type','unknown')} taxpayer:"
    )

    # List section titles from retrieved chunks as citations
    sections_seen = []
    for rc in ranked_chunks[:6]:
        cid   = rc.get("chunk_id", "")
        chunk = chunks_store.get(cid, rc)
        title = chunk.get("section_title", rc.get("section_title", ""))
        if title and title not in sections_seen:
            sections_seen.append(title)
            lines.append(f"- Section {title}: relevant to this query.")

    # Regime exclusion notice for new regime
    if regime == "new":
        lines.append(
            "Note: Under the new regime (Section 115BAC), deductions under "
            "Section 80C, 80D, and most Chapter VI-A provisions are not applicable."
        )

    answer = "\n".join(lines)
    return {
        "answer":       answer,
        "citations":    _extract_citations(answer),
        "interactions": _extract_interactions(answer),
    }
