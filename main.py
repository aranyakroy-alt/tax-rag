"""
main.py — Pipeline orchestrator
================================
Wires all four layers in sequence for a single conversation turn:

  entity_extractor  → extract / merge entity_map
  clarity_agent     → ask clarifying question OR proceed
  decomposer        → break situation into sub-queries
  hybrid_search     → BM25 + dense retrieval with anchor injection
  graph_traverser   → citation-graph expansion
  reranker          → cross-encoder re-ranking
  tangible_synth    → structured answer  (tangible questions)
  reasoning_agent   → chain-of-thought   (intangible / comparison questions)

Public API
----------
run_pipeline(situation_text: str, session: dict) -> dict

  session must be a mutable dict that persists across calls:
    {"entity_map": {}, "turn_count": 0,
     "clarification_history": [], "situation_text": ""}

Returns one of:

  {"type": "clarification", "question": str}

  {"type": "answer",
   "applicable_sections": [{"section": str, "text": str}, ...],
   "reasoning": str,
   "citations": list[str],
   "regime": str,
   "confidence": "high" | "partial"}

Design notes
------------
* Corpus data (CHUNKS_STORE, CITATION_GRAPH) is loaded once at module
  import so repeated calls within a process share the same loaded state.
* The regime gate in step 4 mirrors the one in ragas_runner.py — anchors
  for regime-exclusive sections are dropped before they reach the reranker.
* Post-reranking anchor displacement keeps the final chunk count at
  exactly MAX_FINAL_CHUNKS regardless of how many anchors were injected.
"""

import importlib.util as _ilu
import json
import re
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Bootstrap root config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

import sys
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Pipeline imports
# ---------------------------------------------------------------------------
from corpus.index_store        import load_chunks
from conversation.entity_extractor import extract_entities
from conversation.clarity_agent    import get_next_action
from retrieval.decomposer          import decompose
from retrieval.dual_encoder_search import dual_multi_query_search as multi_query_search
from retrieval.hypothesis_generator import generate_hypothesis, merge_queries
from retrieval.hypothesis_verifier  import verify, any_unvalidated, get_unvalidated
from retrieval.second_pass_retriever import second_pass
from retrieval.graph_traverser     import traverse_citations
from retrieval.reranker            import rerank
from reasoning.tangible_synth      import synthesise
from reasoning.reasoning_agent     import reason

# ---------------------------------------------------------------------------
# Corpus data — loaded once at import time
# ---------------------------------------------------------------------------
_CHUNKS_STORE: Dict = {}
_CITATION_GRAPH: Dict = {}

def _ensure_loaded() -> None:
    """Lazy-load corpus data on first pipeline call."""
    global _CHUNKS_STORE, _CITATION_GRAPH
    if not _CHUNKS_STORE:
        _CHUNKS_STORE = load_chunks()
    if not _CITATION_GRAPH:
        graph_path = ROOT / "corpus" / "processed" / "citation_graph.json"
        _CITATION_GRAPH = json.loads(graph_path.read_text())

# ---------------------------------------------------------------------------
# Regime gate constants  (mirrors ragas_runner.py)
# ---------------------------------------------------------------------------
_OLD_ONLY = {
    "80C", "80CCC", "80CCD1B", "80D", "80E", "80G", "80GG",
    "80TTB", "80TTA", "24b", "10(13A)",
}
_NEW_ONLY = {"87A", "115BAC"}


def _anchor_allowed(hint: str, regime: str) -> bool:
    """Return False if this anchor hint is prohibited for the given regime."""
    if not hint:
        return True
    if regime == "new" and hint in _OLD_ONLY:
        return False
    if regime == "old" and hint in _NEW_ONLY:
        return False
    return True


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def new_session() -> dict:
    """Return a fresh session dict."""
    return {
        "entity_map":            {},
        "turn_count":            0,
        "clarification_history": [],
        "situation_text":        "",
    }


def _merge_entity_map(session_map: dict, fresh: dict) -> dict:
    """
    Merge freshly-extracted entities into the session entity_map.
    Session values that are already set are NOT overridden — the user's
    earlier explicit answers take precedence.
    """
    merged = dict(fresh)
    for k, v in session_map.items():
        if v is not None:
            merged[k] = v
    return merged


# ---------------------------------------------------------------------------
# Answer formatting helpers
# ---------------------------------------------------------------------------

# Phrases that signal a section is being *excluded* in the surrounding text.
# Matched case-insensitively against the ~300 chars around each mention.
_EXCLUSION_PHRASES = re.compile(
    r'not\s+available|not\s+applicable|not\s+allowed|not\s+permitted|'
    r'abolished|excluded|cannot\s+be\s+claimed|cannot\s+claim|'
    r'unavailable|inapplicable|not\s+eligible|does\s+not\s+apply|'
    r'not\s+deductible|disallow|restrict',
    re.IGNORECASE,
)


def _extract_applicable_sections(answer_text: str) -> List[Dict]:
    """
    Parse **only** the 'Part A — APPLICABLE PROVISIONS' block from the
    synthesiser output and return a list of {"section": str, "text": str} dicts.

    Two-layer protection against false positives:
      1. Isolates Part A block (excludes Part B content entirely)
      2. Filters out any extracted section whose immediate text context
         contains exclusion language (e.g. "Section 80C ... abolished")

    Falls back to the first half of the answer text when no Part A marker
    is found (e.g. reasoning-agent path that doesn't use Part A/B blocks).
    """
    sections = []
    seen = set()

    # ------------------------------------------------------------------
    # Layer 1: Isolate Part A block.
    # Strategy: find "Part A" at start of a line (allows em-dashes and
    # other decoration that follow it), then capture everything until the
    # next "Part B" or "Part C" at the start of a line.
    # ------------------------------------------------------------------
    part_a_start = re.search(r'^Part\s+A\b', answer_text,
                              re.IGNORECASE | re.MULTILINE)
    if part_a_start:
        # Find where Part B (or Part C) starts after Part A
        part_b_start = re.search(r'^Part\s+[BC]\b',
                                  answer_text[part_a_start.end():],
                                  re.IGNORECASE | re.MULTILINE)
        if part_b_start:
            block = answer_text[part_a_start.end():
                                part_a_start.end() + part_b_start.start()].strip()
        else:
            block = answer_text[part_a_start.end():].strip()
    else:
        # No Part A marker — take first half as a conservative heuristic
        # (applicable sections are normally listed before exclusions)
        block = answer_text[: max(1, len(answer_text) // 2)]

    # Find section citations within the isolated block only
    patterns = [
        r'\b(?:Section|Sec\.?)\s*(\d+[A-Za-z]{0,5}(?:\([^)]{1,10}\))?)',
        r'\b(\d{2,3}[A-Z]{1,4}(?:\([^)]{1,10}\))?)\b',
    ]
    for pat in patterns:
        for m in re.finditer(pat, block):
            sec = m.group(1)
            if sec not in seen:
                seen.add(sec)
                line_start = block.rfind('\n', 0, m.start()) + 1
                line_end   = block.find('\n', m.end())
                line_end   = line_end if line_end != -1 else len(block)
                line_text  = block[line_start:line_end].strip()

                # ----------------------------------------------------------
                # Layer 2: exclusion-context filter.
                # Look at the 300 chars surrounding the match for any
                # exclusion phrase.  If found, this section is being
                # mentioned *as excluded* — skip it.
                # ----------------------------------------------------------
                ctx_start = max(0, m.start() - 150)
                ctx_end   = min(len(block), m.end() + 150)
                context   = block[ctx_start:ctx_end]
                if _EXCLUSION_PHRASES.search(context):
                    continue

                sections.append({
                    "section": sec,
                    "text":    line_text,
                })

    return sections


def _confidence(ranked_chunks: List[dict]) -> str:
    """
    'high'    — top chunk score > 0.0 (cross-encoder gave a positive signal)
    'partial' — all chunks were anchor-injected at score 0.0 (no reranker signal)
    """
    top_score = max((c.get("score", 0.0) for c in ranked_chunks), default=0.0)
    return "high" if top_score > 0.0 else "partial"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_pipeline_stream(situation_text: str, session: dict):
    """
    Generator version of run_pipeline.

    Yields dicts of two shapes:
      {"type": "step",   "step": str, "label": str}   — progress event
      {"type": "result", "result": dict}               — final pipeline result

    Designed to be driven from an SSE endpoint running in a background thread.
    """
    _ensure_loaded()

    # --- 1. Entity extraction -----------------------------------------------
    yield {"type": "running", "step": "understanding",
           "label": "Extracting entities from your situation…"}

    if situation_text and situation_text.strip():
        session["situation_text"] = situation_text.strip()
    effective_situation = session.get("situation_text", situation_text)

    fresh_map  = extract_entities(effective_situation)
    entity_map = _merge_entity_map(session.get("entity_map", {}), fresh_map)

    _NRI_SIGNALS = re.compile(
        r'\b(nri|non.?resident|abroad|foreign\s+income|dubai|singapore|'
        r'us\s+citizen|uk\s+resident|days\s+in\s+india|rnor|'
        r'section\s+6\s*\(1[Aa]\)|120.?day|182.?day)\b',
        re.IGNORECASE,
    )
    if entity_map.get("residential_status") is None:
        if not _NRI_SIGNALS.search(effective_situation):
            entity_map["residential_status"] = "resident"

    _GOVT_SIGNALS = re.compile(
        r'\b(government|govt|psu|public\s+sector|central\s+government|'
        r'state\s+government|defence|army|navy|air\s+force|ias|ips|ifs|'
        r'nps\s+by\s+employer|employer.*nps|employer\s+contribut|'
        r'gratuity|leave\s+encashment)\b',
        re.IGNORECASE,
    )
    if (entity_map.get("employer_type") is None
            and entity_map.get("income_type") == "salaried"
            and not _GOVT_SIGNALS.search(effective_situation)):
        entity_map["employer_type"] = "private"

    session["entity_map"] = entity_map

    # --- 2. Clarity agent ---------------------------------------------------
    yield {"type": "step", "step": "understanding",
           "label": "Extracting entities from your situation…",
           "detail": "Entities: " + ", ".join(
               f"{k}={v}" for k, v in entity_map.items() if v is not None
           )}
    yield {"type": "running", "step": "clarity_check",
           "label": "Checking if any details are missing…"}

    turn_count = session.get("turn_count", 0)
    asked_dims = [h["dimension"] for h in session.get("clarification_history", [])
                  if h.get("dimension")]
    max_turns  = int(getattr(_cfg, "MAX_CLARIFICATION_TURNS", 3))

    action = get_next_action(entity_map, effective_situation, turn_count, asked_dims)

    if action["action"] == "clarify" and turn_count < max_turns:
        dim      = action["dimension"]
        question = action["question"]
        session["turn_count"] = turn_count + 1
        session["clarification_history"].append({
            "dimension": dim,
            "question":  question,
            "turn":      session["turn_count"],
        })
        yield {"type": "result",
               "result": {"type": "clarification", "question": question}}
        return

    # --- 3. Decompose -------------------------------------------------------
    yield {"type": "step", "step": "clarity_check",
           "label": "Checking if any details are missing…",
           "detail": f"Action: {action['action']}" + (
               f" — dimension: {action.get('dimension','')}" if action.get("dimension") else ""
           )}
    yield {"type": "running", "step": "decomposing",
           "label": "Breaking your question into sub-queries…"}
    sub_queries = decompose(effective_situation, entity_map)
    hypothesis  = generate_hypothesis(effective_situation, entity_map)
    all_queries = merge_queries(sub_queries, hypothesis)

    # Build rich detail lines for the decomposing step
    _hyp_text    = hypothesis.get("hypothesis", "")
    _hyp_conf    = hypothesis.get("confidence", "?")
    _hyp_secs    = ", ".join(hypothesis.get("expected_sections", []))
    _dec_lines   = [
        f"[DEC] hint={sq.get('section_hint','—'):15}  {sq.get('query','')[:65]}"
        for sq in sub_queries
    ]
    _hyp_lines   = [
        f"[HYP] hint={sq.get('section_hint','—'):15}  {sq.get('query','')[:65]}"
        for sq in hypothesis.get("retrieval_queries", [])
    ]
    _decomp_detail = "\n".join([
        f"Hypothesis ({_hyp_conf}): {_hyp_text[:150]}{'…' if len(_hyp_text)>150 else ''}",
        f"Expected sections: {_hyp_secs}",
        "─── Sub-queries ───",
        *_dec_lines,
        "─── Hypothesis queries ───",
        *_hyp_lines,
        f"─── Total after merge: {len(all_queries)} queries ───",
    ])

    # --- 4. Hybrid retrieval ------------------------------------------------
    yield {"type": "step", "step": "decomposing",
           "label": "Breaking your question into sub-queries…",
           "detail": _decomp_detail}
    yield {"type": "running", "step": "retrieving",
           "label": "Searching 5,527 tax law chunks…"}
    candidates = multi_query_search(all_queries)
    if not candidates:
        yield {"type": "result", "result": {
            "type":                "answer",
            "applicable_sections": [],
            "reasoning":           "No relevant provisions found in the corpus.",
            "citations":           [],
            "regime":              entity_map.get("tax_regime", "unknown"),
            "confidence":          "partial",
        }}
        return

    regime_val = entity_map.get("tax_regime", "")
    anchor_candidates  = [c for c in candidates
                          if c.get("anchor") and _anchor_allowed(c.get("section_hint", ""), regime_val)]
    regular_candidates = [c for c in candidates if not c.get("anchor")]

    # --- 5. Citation graph traversal ----------------------------------------
    # Build per-query, per-encoder breakdown for the retrieving step detail
    try:
        from retrieval.dual_encoder_search import (
            _dense_ranked_minilm, _dense_ranked_bge, _bm25_ranked, _get_indexes,
            DENSE_TOP_K as _DTK, SPARSE_TOP_K as _STK,
        )
        _, _, _, _, _cm = _get_indexes()
        def _t(cid): return _cm.get(cid, {}).get("section_title", cid)[:30]
        _ret_lines = [f"{len(candidates)} candidates returned after RRF merge ({len(anchor_candidates)} anchor, {len(regular_candidates)} regular)", "─── Per-query top-3 (MiniLM | BGE | BM25) ───"]
        for qi, sq in enumerate([q for q in all_queries if not q.get("anchor")][:6], 1):
            qtext = sq.get("query", "")
            hint  = sq.get("section_hint", "—")
            src   = "[HYP]" if sq.get("_source") == "hypothesis" else "[DEC]"
            ml    = " · ".join(f"§{_t(c)}" for c in _dense_ranked_minilm(qtext, _DTK)[:3])
            bg    = " · ".join(f"§{_t(c)}" for c in _dense_ranked_bge(qtext, _DTK)[:3])
            bm    = " · ".join(f"§{_t(c)}" for c in _bm25_ranked(qtext, _STK)[:3])
            _ret_lines.append(f"Q{qi:02d} {src} hint={hint}")
            _ret_lines.append(f"     query: {qtext[:70]}")
            _ret_lines.append(f"     MiniLM: {ml}")
            _ret_lines.append(f"     BGE:    {bg}")
            _ret_lines.append(f"     BM25:   {bm}")
        _retrieval_detail = "\n".join(_ret_lines)
    except Exception:
        _retrieval_detail = f"{len(candidates)} candidate chunks retrieved ({len(anchor_candidates)} anchor, {len(regular_candidates)} regular)"

    yield {"type": "step", "step": "retrieving",
           "label": "Searching 5,527 tax law chunks…",
           "detail": _retrieval_detail}
    yield {"type": "running", "step": "traversing",
           "label": "Expanding citation graph…"}
    seed_ids  = [c["chunk_id"] for c in regular_candidates]
    traversed = traverse_citations(
        seed_ids, _CITATION_GRAPH,
        max_depth=2, max_additional_chunks=10,
        chunks_store=_CHUNKS_STORE,
    )

    # --- 6. Rerank ----------------------------------------------------------
    _new_nodes = len(traversed) - len(seed_ids)
    yield {"type": "step", "step": "traversing",
           "label": "Expanding citation graph…",
           "detail": f"{len(traversed)} total chunks (seed: {len(seed_ids)}, +{max(0,_new_nodes)} via citation graph)"}
    yield {"type": "running", "step": "reranking",
           "label": "Re-ranking chunks by legal relevance…"}
    top_n  = int(getattr(_cfg, "MAX_FINAL_CHUNKS", 10))
    # MaxSim: score each chunk against every sub-query, take max score
    rerank_query = f"{hypothesis.get('hypothesis', '')} {effective_situation}".strip()
    ranked = rerank(rerank_query, traversed, _CHUNKS_STORE,
                    top_n=top_n, sub_queries=all_queries)

    ranked_ids      = {r["chunk_id"] for r in ranked}
    missing_anchors = [a for a in anchor_candidates if a["chunk_id"] not in ranked_ids]
    if missing_anchors:
        n_inject = min(len(missing_anchors), len(ranked))
        ranked   = ranked[: len(ranked) - n_inject]
        for a in missing_anchors[:n_inject]:
            ranked.append({
                "chunk_id":       a["chunk_id"],
                "score":          0.0,
                "anchor":         True,
                "section_title":  a.get("section_title", ""),
                "doc_type":       a.get("doc_type", ""),
                "doc_id":         a.get("doc_id", ""),
                "text":           a.get("text", ""),
                "context_header": a.get("context_header", ""),
                "page_start":     a.get("page_start"),
                "page_end":       a.get("page_end"),
            })

    # --- 7. Verify hypothesis + second-pass recovery ------------------------
    verification = verify(hypothesis, ranked)
    if any_unvalidated(verification):
        existing_ids = {r["chunk_id"] for r in ranked}
        new_ids = second_pass(get_unvalidated(verification), hypothesis, existing_ids)
        if new_ids:
            all_ids = [r["chunk_id"] for r in ranked] + list(new_ids)
            ranked = rerank(rerank_query, all_ids, _CHUNKS_STORE,
                            top_n=top_n, sub_queries=all_queries)

    # --- 8. Synthesis -------------------------------------------------------
    has_intangible = any(sq.get("type") == "intangible" for sq in all_queries)
    def _score_label(r):
        s = r.get("score", 0.0)
        anchor = r.get("anchor", False)
        if anchor:
            return "anchor"
        elif s > 0.5:
            return f"✓ {s:.2f}"
        elif s > 0.0:
            return f"~ {s:.2f}"
        else:
            return f"✗ {s:.2f}"
    def _chunk_preview(r):
        mq = r.get("matched_query", "")
        title = r.get("section_title", "?")[:35]
        return f"§{title} [{_score_label(r)}] via \"{mq[:55]}\""
    _n_positive = sum(1 for r in ranked if r.get("score", 0.0) > 0 and not r.get("anchor"))
    _n_anchor   = sum(1 for r in ranked if r.get("anchor"))
    # Build a rich rerank table for the UI
    _cov_summary = []
    for sec in hypothesis.get("expected_sections", []):
        v = verification.get(sec, {})
        st = v.get("status", "unvalidated")
        icon = "✓" if st == "validated" else ("~" if st == "weak_match" else "✗")
        _cov_summary.append(f"{icon} §{sec} ({st})")
    _rerank_lines = [
        f"MaxSim: {len(all_queries)} sub-queries × {len(traversed)} chunks → top {len(ranked)}",
        f"Rerank query: {rerank_query[:120]}{'…' if len(rerank_query)>120 else ''}",
        "─── Ranked chunks ───",
    ]
    for i, r in enumerate(ranked, 1):
        score_s = "anchor" if r.get("anchor") else f"{r.get('score',0):.3f}"
        title   = r.get("section_title", "?")[:35]
        mq      = r.get("matched_query", "—")[:60]
        _rerank_lines.append(f"[{i:2d}] {score_s:8}  §{title}  ← \"{mq}\"")
    if _cov_summary:
        _rerank_lines.append("─── Hypothesis verification ───")
        _rerank_lines += _cov_summary
        _rerank_lines.append(f"Coverage: {verification.get('coverage', 0):.2f}")
    _rerank_detail = "\n".join(_rerank_lines)
    yield {"type": "step", "step": "reranking",
           "label": "Re-ranking chunks by legal relevance…",
           "detail": _rerank_detail}
    yield {"type": "running", "step": "synthesising",
           "label": "Synthesising answer from statutes (Claude Sonnet)…"}

    if has_intangible:
        result_raw  = reason(effective_situation, entity_map, ranked,
                             _CHUNKS_STORE, all_queries, verification=verification)
        answer_text = (result_raw.get("reasoning", "") + " " +
                       result_raw.get("conclusion", "")).strip()
        citations   = result_raw.get("citations", [])
    else:
        result_raw  = synthesise(effective_situation, entity_map, ranked,
                                 _CHUNKS_STORE, sub_queries)
        answer_text = result_raw.get("answer", "")
        citations   = result_raw.get("citations", [])

    # --- 8. Post-process & return -------------------------------------------
    applicable_sections = _extract_applicable_sections(answer_text)
    _OLD_ONLY_NORM = {s.upper() for s in _OLD_ONLY}
    if regime_val == "new":
        applicable_sections = [s for s in applicable_sections
                                if s["section"].upper() not in _OLD_ONLY_NORM]
    elif regime_val == "old":
        _new_prohibited = {s.upper() for s in _NEW_ONLY}
        applicable_sections = [s for s in applicable_sections
                                if s["section"].upper() not in _new_prohibited]

    confidence = _confidence(ranked)
    session["turn_count"] = session.get("turn_count", 0) + 1

    yield {"type": "step", "step": "synthesising",
           "label": "Synthesising answer from statutes (Claude Sonnet)…",
           "detail": f"Mode: {'reason (intangible)' if has_intangible else 'synthesise'} · {len(citations)} citation(s) · confidence: {confidence}"}
    yield {"type": "result", "result": {
        "type":                "answer",
        "applicable_sections": applicable_sections,
        "reasoning":           answer_text,
        "citations":           citations,
        "regime":              entity_map.get("tax_regime", "unknown"),
        "confidence":          confidence,
        "hypothesis":          hypothesis.get("hypothesis", ""),
        "verified_citations":  verification["summary"].get("validated", []),
        "weak_citations":      verification["summary"].get("weak_match", []),
        "unverified_citations": verification["summary"].get("unvalidated", []),
        "coverage":            verification.get("coverage", 1.0),
    }}


def run_pipeline(situation_text: str, session: dict) -> dict:
    """
    Run one turn of the pipeline.

    Mutates `session` in-place:
      - merges entity_map from current extraction
      - increments turn_count on clarification turns
      - appends to clarification_history

    Parameters
    ----------
    situation_text : str   — current user input (may be the same across turns)
    session        : dict  — mutable session dict (see module docstring)

    Returns
    -------
    {"type": "clarification", "question": str}  — agent needs more info
    {"type": "answer", ...}                      — grounded answer with citations
    """
    _ensure_loaded()

    # ------------------------------------------------------------------
    # 1. Update situation_text in session (use latest non-empty input)
    # ------------------------------------------------------------------
    if situation_text and situation_text.strip():
        session["situation_text"] = situation_text.strip()

    effective_situation = session.get("situation_text", situation_text)

    # ------------------------------------------------------------------
    # 2. Entity extraction — merge with session state
    # ------------------------------------------------------------------
    fresh_map = extract_entities(effective_situation)
    entity_map = _merge_entity_map(session.get("entity_map", {}), fresh_map)

    # Soft default: residential_status defaults to "resident" when the
    # situation contains no NRI / foreign / abroad signals.  The extractor
    # correctly returns None when the dim is not mentioned, but for a
    # domestic-first product the absence of NRI language is strong evidence
    # that the user is a resident.  This prevents the clarity agent from
    # blocking on residential_status for every domestic salaried user.
    _NRI_SIGNALS = re.compile(
        r'\b(nri|non.?resident|abroad|foreign\s+income|dubai|singapore|'
        r'us\s+citizen|uk\s+resident|days\s+in\s+india|rnor|'
        r'section\s+6\s*\(1[Aa]\)|120.?day|182.?day)\b',
        re.IGNORECASE,
    )
    if entity_map.get("residential_status") is None:
        if not _NRI_SIGNALS.search(effective_situation):
            entity_map["residential_status"] = "resident"

    # Soft default: employer_type → "private" for salaried users when no
    # government / PSU / defence keywords appear in the situation.
    # Rationale: private-sector employment is the dominant case for domestic
    # salaried users.  Without this default the HyDE path asks about
    # employer_type whenever "NPS" appears in text (e.g. "NPS through my own
    # account"), even though the question is not meaningful for a private
    # employee making voluntary self-contributions.
    _GOVT_SIGNALS = re.compile(
        r'\b(government|govt|psu|public\s+sector|central\s+government|'
        r'state\s+government|defence|army|navy|air\s+force|ias|ips|ifs|'
        r'nps\s+by\s+employer|employer.*nps|employer\s+contribut|'
        r'gratuity|leave\s+encashment)\b',
        re.IGNORECASE,
    )
    if (entity_map.get("employer_type") is None
            and entity_map.get("income_type") == "salaried"
            and not _GOVT_SIGNALS.search(effective_situation)):
        entity_map["employer_type"] = "private"

    session["entity_map"] = entity_map

    # ------------------------------------------------------------------
    # 3. Clarity agent — ask at most MAX_TURNS questions
    # ------------------------------------------------------------------
    turn_count   = session.get("turn_count", 0)
    asked_dims   = [h["dimension"] for h in session.get("clarification_history", [])
                    if h.get("dimension")]
    max_turns    = int(getattr(_cfg, "MAX_CLARIFICATION_TURNS", 3))

    action = get_next_action(entity_map, effective_situation, turn_count, asked_dims)

    if action["action"] == "clarify" and turn_count < max_turns:
        dim      = action["dimension"]
        question = action["question"]
        session["turn_count"] = turn_count + 1
        session["clarification_history"].append({
            "dimension": dim,
            "question":  question,
            "turn":      session["turn_count"],
        })
        return {"type": "clarification", "question": question}

    # ------------------------------------------------------------------
    # 4. Decompose into sub-queries + generate hypothesis
    # ------------------------------------------------------------------
    sub_queries = decompose(effective_situation, entity_map)
    hypothesis  = generate_hypothesis(effective_situation, entity_map)
    all_queries = merge_queries(sub_queries, hypothesis)

    # ------------------------------------------------------------------
    # 5. Hybrid retrieval with anchor injection
    # ------------------------------------------------------------------
    candidates = multi_query_search(all_queries)
    if not candidates:
        return {
            "type":                "answer",
            "applicable_sections": [],
            "reasoning":           "No relevant provisions found in the corpus.",
            "citations":           [],
            "regime":              entity_map.get("tax_regime", "unknown"),
            "confidence":          "partial",
        }

    # ------------------------------------------------------------------
    # 6. Regime gate — drop anchors for prohibited sections
    # ------------------------------------------------------------------
    regime_val = entity_map.get("tax_regime", "")

    anchor_candidates = [
        c for c in candidates
        if c.get("anchor") and _anchor_allowed(c.get("section_hint", ""), regime_val)
    ]
    regular_candidates = [c for c in candidates if not c.get("anchor")]

    # ------------------------------------------------------------------
    # 7. Citation graph traversal (regular candidates only)
    # ------------------------------------------------------------------
    seed_ids  = [c["chunk_id"] for c in regular_candidates]
    traversed = traverse_citations(
        seed_ids, _CITATION_GRAPH,
        max_depth=2, max_additional_chunks=10,
        chunks_store=_CHUNKS_STORE,
    )

    # ------------------------------------------------------------------
    # 8. Rerank, then post-reranking anchor displacement
    # ------------------------------------------------------------------
    top_n  = int(getattr(_cfg, "MAX_FINAL_CHUNKS", 10))
    rerank_query = f"{hypothesis.get('hypothesis', '')} {effective_situation}".strip()
    ranked = rerank(rerank_query, traversed, _CHUNKS_STORE,
                    top_n=top_n, sub_queries=all_queries)

    ranked_ids = {r["chunk_id"] for r in ranked}
    missing_anchors = [
        a for a in anchor_candidates if a["chunk_id"] not in ranked_ids
    ]
    if missing_anchors:
        n_inject = min(len(missing_anchors), len(ranked))
        ranked   = ranked[: len(ranked) - n_inject]
        for a in missing_anchors[:n_inject]:
            ranked.append({
                "chunk_id":       a["chunk_id"],
                "score":          0.0,
                "anchor":         True,
                "section_title":  a.get("section_title", ""),
                "doc_type":       a.get("doc_type", ""),
                "doc_id":         a.get("doc_id", ""),
                "text":           a.get("text", ""),
                "context_header": a.get("context_header", ""),
                "page_start":     a.get("page_start"),
                "page_end":       a.get("page_end"),
            })

    # ------------------------------------------------------------------
    # 9. Verify hypothesis + second-pass recovery
    # ------------------------------------------------------------------
    verification = verify(hypothesis, ranked)
    if any_unvalidated(verification):
        existing_ids = {r["chunk_id"] for r in ranked}
        new_ids = second_pass(get_unvalidated(verification), hypothesis, existing_ids)
        if new_ids:
            all_ids = [r["chunk_id"] for r in ranked] + list(new_ids)
            ranked = rerank(rerank_query, all_ids, _CHUNKS_STORE,
                            top_n=top_n, sub_queries=all_queries)

    # ------------------------------------------------------------------
    # 10. Synthesis — tangible or reasoning agent
    # ------------------------------------------------------------------
    has_intangible = any(sq.get("type") == "intangible" for sq in all_queries)

    if has_intangible:
        result_raw  = reason(effective_situation, entity_map, ranked,
                             _CHUNKS_STORE, all_queries, verification=verification)
        answer_text = (result_raw.get("reasoning", "") + " " +
                       result_raw.get("conclusion", "")).strip()
        citations   = result_raw.get("citations", [])
    else:
        result_raw  = synthesise(effective_situation, entity_map, ranked,
                                 _CHUNKS_STORE, all_queries, verification=verification)
        answer_text = result_raw.get("answer", "")
        citations   = result_raw.get("citations", [])

    # ------------------------------------------------------------------
    # 10. Format and return
    # ------------------------------------------------------------------
    applicable_sections = _extract_applicable_sections(answer_text)

    # Hard regime gate: remove any section that is provably prohibited for
    # the declared regime.  This is a deterministic post-filter that prevents
    # LLM non-determinism from putting OLD_REGIME_ONLY sections into
    # applicable_sections for a new-regime user (and vice-versa).
    _OLD_ONLY_NORM = {s.upper() for s in _OLD_ONLY}
    if regime_val == "new":
        applicable_sections = [
            s for s in applicable_sections
            if s["section"].upper() not in _OLD_ONLY_NORM
        ]
    elif regime_val == "old":
        _new_prohibited = {s.upper() for s in _NEW_ONLY}
        applicable_sections = [
            s for s in applicable_sections
            if s["section"].upper() not in _new_prohibited
        ]

    confidence = _confidence(ranked)

    # Increment turn_count to reflect the answer turn
    session["turn_count"] = session.get("turn_count", 0) + 1

    return {
        "type":                "answer",
        "applicable_sections": applicable_sections,
        "reasoning":           answer_text,
        "citations":           citations,
        "regime":              entity_map.get("tax_regime", "unknown"),
        "confidence":          confidence,
        "hypothesis":          hypothesis.get("hypothesis", ""),
        "verified_citations":  verification["summary"].get("validated", []),
        "weak_citations":      verification["summary"].get("weak_match", []),
        "unverified_citations": verification["summary"].get("unvalidated", []),
        "coverage":            verification.get("coverage", 1.0),
    }
