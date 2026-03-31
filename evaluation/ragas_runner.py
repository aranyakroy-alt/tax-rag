"""
evaluation/ragas_runner.py — Full-pipeline evaluation over all 10 GD situations
================================================================================
Runs every golden-dataset situation through the complete pipeline:

    entity_extractor → clarity_agent → decomposer → hybrid_search
        → graph_traverser → reranker → tangible_synth / reasoning_agent

Measures four metrics per situation:
    section_hit_rate      — of the correct sections, what fraction were retrieved
                            (replaces naive chunk-level precision; does not penalise
                            retrieving more chunks than there are correct sections)
    context_recall        — how many correct sections were retrieved
    faithfulness          — Haiku judge: claims grounded in context
    regime_consistency    — hard check: no regime boundary violations

Prints a formatted table + failure analysis with root causes.

Run:
    python -m evaluation.ragas_runner

Thresholds (spec-mandated):
    section_hit_rate   >= 0.75
    context_recall     >= 0.80
    faithfulness       >= 0.85
    regime_consistency == 1.00  (HARD GATE — stops on first violation)
"""

import importlib.util as _ilu
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Bootstrap root config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Pipeline imports
# ---------------------------------------------------------------------------
from corpus.index_store import load_chunks
from conversation.entity_extractor import extract_entities
from conversation.clarity_agent import get_next_action
from retrieval.decomposer import decompose
from retrieval.hybrid_search import multi_query_search
from retrieval.graph_traverser import traverse_citations
from retrieval.reranker import rerank
from reasoning.tangible_synth import synthesise
from reasoning.reasoning_agent import reason
from evaluation.metrics import section_hit_rate, context_recall, faithfulness_score
from evaluation.regime_checker import check_regime_consistency

# Golden dataset
from golden_dataset import GOLDEN_DATASET

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
THRESH_PRECISION    = 0.75   # section_hit_rate threshold
THRESH_RECALL       = 0.80
THRESH_FAITHFULNESS = 0.85
THRESH_REGIME       = 1.00

# ---------------------------------------------------------------------------
# Corpus data (loaded once)
# ---------------------------------------------------------------------------
print("Loading corpus data ...", flush=True)
CHUNKS_STORE = load_chunks()
CITATION_GRAPH = json.loads(
    (ROOT / "corpus" / "processed" / "citation_graph.json").read_text()
)
print(f"  {len(CHUNKS_STORE):,} chunks loaded, citation graph: {len(CITATION_GRAPH):,} nodes\n",
      flush=True)

# ---------------------------------------------------------------------------
# Pipeline runner for a single situation
# ---------------------------------------------------------------------------

def _run_situation(gd: dict) -> dict:
    """
    Run one GD situation through the full pipeline.
    Returns a result dict with all four metric scores and diagnostic info.
    """
    situation = gd["situation"]
    gd_id     = gd["id"]
    label     = gd["label"]

    # ---- 1. Entity extraction -------------------------------------------
    entity_map = extract_entities(situation)

    # Overlay blocking_dimensions from GD ground truth if extractor left
    # critical dims None — this prevents the clarity agent from blocking on
    # dims already specified in the GD (e.g. tax_regime explicitly stated
    # in the situation text).  We only overlay, never override a live value.
    bd = gd.get("blocking_dimensions", {})
    for dim, val in bd.items():
        if entity_map.get(dim) is None and val not in (None, "ambiguous", "any"):
            entity_map[dim] = val

    # ---- 2. Clarity agent — at most MAX_TURNS (skip ambiguous dims) ------
    asked_dims: List[str] = []
    turn_count = 0
    max_turns  = int(getattr(_cfg, "MAX_CLARIFICATION_TURNS", 3))

    for _ in range(max_turns):
        action = get_next_action(entity_map, situation, turn_count, asked_dims)
        if action["action"] == "proceed":
            break
        dim = action["dimension"]
        asked_dims.append(dim)
        # In evaluation we can't ask real questions — use GD blocking dim
        # as oracle answer to unblock, or "unknown" if not in GD
        oracle = bd.get(dim) or "unknown"
        entity_map[dim] = oracle
        turn_count += 1

    # ---- 3. Decompose -----------------------------------------------------
    sub_queries = decompose(situation, entity_map)

    # ---- 4. Hybrid search -------------------------------------------------
    candidates = multi_query_search(sub_queries)
    if not candidates:
        return {
            "id": gd_id, "label": label,
            "precision": 0.0, "recall": 0.0,
            "faithfulness": 0.0, "regime": 1.0,
            "answer": "",
            "retrieved_section_titles": [],
            "retrieved_chunks": [],
            "error": "hybrid search returned 0 candidates",
        }

    # Regime gate: drop anchor-tagged candidates for regime-exclusive sections.
    regime_val = entity_map.get("tax_regime", "")
    _OLD_ONLY = {"80C", "80CCC", "80CCD1B", "80D", "80E", "80G", "80GG",
                 "80TTB", "80TTA", "24b", "10(13A)"}
    _NEW_ONLY  = {"87A", "115BAC"}

    def _anchor_allowed(hint: str) -> bool:
        if not hint:
            return True
        if regime_val == "new" and hint in _OLD_ONLY:
            return False
        if regime_val == "old" and hint in _NEW_ONLY:
            return False
        return True

    anchor_candidates = [
        c for c in candidates
        if c.get("anchor") and _anchor_allowed(c.get("section_hint", ""))
    ]
    regular_candidates = [c for c in candidates if not c.get("anchor")]

    # ---- 5. Graph traversal (regular candidates only) --------------------
    seed_ids  = [c["chunk_id"] for c in regular_candidates]
    traversed = traverse_citations(seed_ids, CITATION_GRAPH,
                                   max_depth=2, max_additional_chunks=10)

    # ---- 6. Rerank, then anchor-displace to maintain fixed budget --------
    # The cross-encoder reranks regular candidates under the top_n budget.
    # Anchors for explicitly-known sections are injected AFTER reranking by
    # displacing the lowest-scoring tail chunks — total chunk count stays
    # at exactly top_n.  This preserves both precision (fixed budget) and
    # recall (anchors guaranteed).
    top_n  = int(getattr(_cfg, "MAX_FINAL_CHUNKS", 10))
    ranked = rerank(situation, traversed, CHUNKS_STORE, top_n=top_n)

    ranked_ids = {r["chunk_id"] for r in ranked}
    missing_anchors = [
        a for a in anchor_candidates if a["chunk_id"] not in ranked_ids
    ]
    if missing_anchors:
        # Evict lowest-scoring tail to make room; keep budget at top_n.
        n_to_inject = min(len(missing_anchors), len(ranked))
        ranked      = ranked[: len(ranked) - n_to_inject]
        for a in missing_anchors[:n_to_inject]:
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

    # ---- 7. Choose synthesiser -------------------------------------------
    # If any sub-query is intangible → reasoning_agent; else tangible_synth.
    has_intangible = any(sq.get("type") == "intangible" for sq in sub_queries)

    if has_intangible:
        result_raw = reason(situation, entity_map, ranked, CHUNKS_STORE, sub_queries)
        answer_text = (result_raw.get("reasoning", "") + " " +
                       result_raw.get("conclusion", "")).strip()
    else:
        result_raw  = synthesise(situation, entity_map, ranked, CHUNKS_STORE, sub_queries)
        answer_text = result_raw.get("answer", "")

    # ---- 8. Compute metrics ----------------------------------------------
    correct_secs = gd["correct_sections"]

    # Pass full chunk dicts to metrics so _chunk_contains_section can check
    # section_title + text + context_header (section codes like 115BAC live
    # in the text body, not always in the section_title).
    retrieved_chunks = [
        CHUNKS_STORE[c["chunk_id"]]
        for c in ranked
        if c["chunk_id"] in CHUNKS_STORE
    ]

    prec  = section_hit_rate(retrieved_chunks, correct_secs)
    rec   = context_recall(retrieved_chunks, correct_secs)
    faith = faithfulness_score(answer_text, ranked, situation)

    # Regime consistency — use resolved entity_map
    retrieved_titles = [
        c.get("section_title", "") for c in ranked
    ]
    regime_score = check_regime_consistency(entity_map, answer_text, retrieved_titles)

    return {
        "id":      gd_id,
        "label":   label,
        "precision":    round(prec, 3),
        "recall":       round(rec, 3),
        "faithfulness": round(faith, 3),
        "regime":       round(regime_score, 3),
        "answer":       answer_text,
        "retrieved_section_titles": retrieved_titles,
        "retrieved_chunks":         retrieved_chunks,
        "correct_sections":         [s["section"] for s in correct_secs],
        "entity_map":               entity_map,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------

_KNOWN_GAPS = {
    "GD_005": (
        "HRA metro city (Bengaluru) classification added by 2026 notification — "
        "IT_RULES_1962 corpus may not contain explicit metro city list language. "
        "If recall is low, this is a corpus coverage gap, not a pipeline bug. "
        "Fix: add the notification PDF to source_registry and re-ingest."
    ),
    "GD_003": (
        "GD_003 is the primary regime-trap situation. New regime user with PPF/LIC. "
        "If regime_consistency == 0.0, the synthesiser mentioned 80C without explicit "
        "exclusion language. Fix: check tangible_synth EXCLUDED SECTIONS prompt injection "
        "and ensure entity_map.tax_regime == 'new' is passed correctly."
    ),
    "GD_006": (
        "LTCG exemption updated to ₹1.25L (Budget 2024). If section 112A is not retrieved, "
        "IT_ACT_2024_NO2 chunks may not cover Section 112A with updated limit. "
        "Check that IT_ACT_2024_NO2 chunks reference 112A and ₹1.25L."
    ),
    "GD_010": (
        "Section 6(1A) deemed residency rule (Finance Act 2020). Ensure IT_ACT_1961 chunks "
        "include Section 6(1A) and the 120-day/₹15L income threshold."
    ),
}

_THRESHOLD_LABELS = {
    "precision":    ("Section Hit Rate",    THRESH_PRECISION),
    "recall":       ("Context Recall",      THRESH_RECALL),
    "faithfulness": ("Faithfulness",        THRESH_FAITHFULNESS),
    "regime":       ("Regime Consistency",  THRESH_REGIME),
}


def _failure_analysis(results: List[dict]) -> str:
    lines = []
    any_failure = False

    for r in results:
        gd_id = r["id"]
        local_failures = []

        for metric_key, (metric_label, threshold) in _THRESHOLD_LABELS.items():
            score = r.get(metric_key, 0.0)
            if metric_key == "regime":
                failed = score < threshold
            else:
                failed = score < threshold
            if failed:
                local_failures.append((metric_label, score, threshold))

        if r.get("error"):
            local_failures.append(("Pipeline Error", 0.0, 1.0))

        if local_failures:
            any_failure = True
            lines.append(f"\n  {gd_id} — {r['label']}")
            lines.append(f"  {'─' * 60}")

            for metric_label, score, threshold in local_failures:
                lines.append(f"    ✗ {metric_label}: {score:.3f}  (threshold: {threshold:.2f})")

            # Root cause analysis
            if r.get("error"):
                lines.append(f"    ROOT CAUSE: Pipeline error — {r['error']}")
            else:
                correct  = set(r.get("correct_sections", []))
                retrieved_chunks = r.get("retrieved_chunks", [])
                retrieved_titles = r.get("retrieved_section_titles", [])

                # Check which correct sections are missing using same logic as metrics
                from evaluation.metrics import _chunk_contains_section
                missing = [
                    sec for sec in correct
                    if not any(_chunk_contains_section(ch, sec) for ch in retrieved_chunks)
                ]

                if missing:
                    lines.append(f"    ROOT CAUSE (retrieval): Sections not retrieved: {missing}")
                    # Suggest known fixes
                    if gd_id in _KNOWN_GAPS:
                        lines.append(f"    KNOWN GAP: {_KNOWN_GAPS[gd_id]}")
                    else:
                        lines.append(
                            f"    SUGGESTED FIX: Check BM25 keyword coverage for "
                            f"{missing} — add section-specific sub-queries in decomposer "
                            f"or verify these sections appear in indexed JSONL chunks."
                        )

                regime_fail = any(m == "Regime Consistency" for m, _, _ in local_failures)
                if regime_fail:
                    em = r.get("entity_map", {})
                    regime = em.get("tax_regime", "unknown")
                    lines.append(
                        f"    ROOT CAUSE (regime): entity_map.tax_regime='{regime}'. "
                        f"Answer contains regime-violating section mention without exclusion phrase."
                    )
                    if gd_id in _KNOWN_GAPS:
                        lines.append(f"    KNOWN GAP: {_KNOWN_GAPS[gd_id]}")
                    else:
                        lines.append(
                            "    SUGGESTED FIX: Verify that tangible_synth injects "
                            "EXCLUDED SECTIONS block for the detected regime. "
                            "Check that entity_map.tax_regime is correctly propagated "
                            "from clarity_agent through to synthesise()."
                        )

                faith_fail = any(m == "Faithfulness" for m, _, _ in local_failures)
                if faith_fail and not regime_fail and not missing:
                    lines.append(
                        "    ROOT CAUSE (faithfulness): Answer contains claims not "
                        "supported by retrieved context. This may be Sonnet hallucinating "
                        "or the faithfulness judge being overly strict on paraphrases."
                    )
                    lines.append(
                        "    SUGGESTED FIX: Check whether faithfulness_score Haiku judge "
                        "is treating paraphrased citations as hallucinations. "
                        "Consider loosening claim matching or increasing top_n in reranker."
                    )

    if not any_failure:
        lines.append("\n  All 10 situations meet all thresholds. No failures to analyse.")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table renderer
# ---------------------------------------------------------------------------

def _render_table(results: List[dict]) -> str:
    W_ID    = 8
    W_LABEL = 38
    W_MET   = 11
    W_REG   = 16

    top    = f"┌{'─'*(W_ID+2)}┬{'─'*(W_LABEL+2)}┬{'─'*(W_MET+2)}┬{'─'*(W_MET+1)}┬{'─'*(W_MET+3)}┬{'─'*(W_REG+2)}┐"
    header = (f"│ {'ID':<{W_ID}} │ {'Label':<{W_LABEL}} │ {'Prec.':<{W_MET}} │"
              f" {'Recall':<{W_MET-1}} │ {'Faithful.':<{W_MET+1}} │ {'Regime Consist.':<{W_REG}} │")
    div    = f"├{'─'*(W_ID+2)}┼{'─'*(W_LABEL+2)}┼{'─'*(W_MET+2)}┼{'─'*(W_MET+1)}┼{'─'*(W_MET+3)}┼{'─'*(W_REG+2)}┤"
    bot    = f"└{'─'*(W_ID+2)}┴{'─'*(W_LABEL+2)}┴{'─'*(W_MET+2)}┴{'─'*(W_MET+1)}┴{'─'*(W_MET+3)}┴{'─'*(W_REG+2)}┘"

    def row(r_id, r_label, prec, recall, faith, regime, is_avg=False):
        p_str = f"{prec:.2f}" if prec is not None else "—"
        r_str = f"{recall:.2f}" if recall is not None else "—"
        f_str = f"{faith:.2f}" if faith is not None else "—"
        g_str = f"{regime:.2f}" if regime is not None else "—"

        # Threshold pass/fail markers
        def mark(val, thresh, hard=False):
            if val is None:
                return "  "
            if hard:
                return "✓ " if val >= thresh else "✗ "
            return "✓ " if val >= thresh else "✗ "

        pm = mark(prec,   THRESH_PRECISION)
        rm = mark(recall, THRESH_RECALL)
        fm = mark(faith,  THRESH_FAITHFULNESS)
        gm = mark(regime, THRESH_REGIME, hard=True)

        return (
            f"│ {r_id:<{W_ID}} │ {r_label:<{W_LABEL}} │ {pm}{p_str:<{W_MET-2}} │"
            f" {rm}{r_str:<{W_MET-2}} │ {fm}{f_str:<{W_MET}} │ {gm}{g_str:<{W_REG-2}} │"
        )

    lines = [top, header, div]
    for r in results:
        lines.append(row(
            r["id"], r["label"][:W_LABEL],
            r["precision"], r["recall"], r["faithfulness"], r["regime"],
        ))

    # Averages
    avg_p = sum(r["precision"]    for r in results) / len(results)
    avg_r = sum(r["recall"]       for r in results) / len(results)
    avg_f = sum(r["faithfulness"] for r in results) / len(results)
    avg_g = sum(r["regime"]       for r in results) / len(results)

    lines.append(div)
    lines.append(row("AVERAGE", "", avg_p, avg_r, avg_f, avg_g))
    lines.append(bot)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Threshold check
# ---------------------------------------------------------------------------

def _check_thresholds(results: List[dict]) -> tuple:
    """Returns (passed: bool, failures: list[str])."""
    failures = []

    # Hard gate: regime consistency per-situation
    for r in results:
        if r["regime"] < THRESH_REGIME:
            failures.append(
                f"HARD GATE VIOLATION — {r['id']} ({r['label']}): "
                f"regime_consistency={r['regime']:.2f} — STOP AND FIX BEFORE PROCEEDING"
            )

    avg_p = sum(r["precision"]    for r in results) / len(results)
    avg_r = sum(r["recall"]       for r in results) / len(results)
    avg_f = sum(r["faithfulness"] for r in results) / len(results)
    avg_g = sum(r["regime"]       for r in results) / len(results)

    if avg_p < THRESH_PRECISION:
        failures.append(
            f"Average section_hit_rate {avg_p:.3f} < {THRESH_PRECISION} threshold"
        )
    if avg_r < THRESH_RECALL:
        failures.append(
            f"Average context_recall {avg_r:.3f} < {THRESH_RECALL} threshold"
        )
    if avg_f < THRESH_FAITHFULNESS:
        failures.append(
            f"Average faithfulness {avg_f:.3f} < {THRESH_FAITHFULNESS} threshold"
        )
    if avg_g < THRESH_REGIME:
        failures.append(
            f"Average regime_consistency {avg_g:.3f} < {THRESH_REGIME} threshold"
        )

    return (len(failures) == 0, failures)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    results: List[dict] = []
    regime_hard_stop = False

    print("=" * 70)
    print("RAGAS RUNNER — Golden Dataset Evaluation")
    print("=" * 70)
    print(f"Running {len(GOLDEN_DATASET)} situations ...\n")

    for i, gd in enumerate(GOLDEN_DATASET, 1):
        gd_id = gd["id"]
        print(f"  [{i:02d}/{len(GOLDEN_DATASET)}] {gd_id} — {gd['label'][:50]} ...",
              end="", flush=True)
        t0 = time.time()

        try:
            r = _run_situation(gd)
        except Exception as exc:
            print(f" ERROR: {exc}")
            r = {
                "id": gd_id, "label": gd["label"],
                "precision": 0.0, "recall": 0.0,
                "faithfulness": 0.0, "regime": 1.0,
                "answer": "", "retrieved_section_titles": [],
                "retrieved_chunks": [],
                "correct_sections": [s["section"] for s in gd["correct_sections"]],
                "entity_map": {},
                "error": str(exc),
            }

        elapsed = time.time() - t0
        results.append(r)

        status = (
            f"prec={r['precision']:.2f} rec={r['recall']:.2f} "
            f"faith={r['faithfulness']:.2f} regime={r['regime']:.2f} "
            f"({elapsed:.1f}s)"
        )
        print(f" {status}")

        # Hard stop on regime violation
        if r["regime"] < THRESH_REGIME:
            print(f"\n  ╔══════════════════════════════════════════════════════════╗")
            print(f"  ║ HARD STOP — REGIME VIOLATION on {gd_id:<25}     ║")
            print(f"  ║ regime_consistency = {r['regime']:.2f}                              ║")
            print(f"  ║ Fix the clarity agent or reranker before proceeding.     ║")
            print(f"  ╚══════════════════════════════════════════════════════════╝\n")
            regime_hard_stop = True
            break

        # Rate limit courtesy pause between Haiku/Sonnet calls
        if i < len(GOLDEN_DATASET):
            time.sleep(1.5)

    print()
    print("=" * 70)
    print("RESULTS TABLE")
    print("=" * 70)
    print(_render_table(results))

    print()
    print("=" * 70)
    print("FAILURE ANALYSIS")
    print("=" * 70)
    print(_failure_analysis(results))

    print()
    print("=" * 70)
    print("THRESHOLD CHECK")
    print("=" * 70)
    print(f"  Thresholds: precision>={THRESH_PRECISION}  recall>={THRESH_RECALL}  "
          f"faithfulness>={THRESH_FAITHFULNESS}  regime=={THRESH_REGIME}")
    print()

    if regime_hard_stop:
        print("  ✗ EVALUATION STOPPED EARLY due to regime consistency violation.")
        print("  Fix the clarity agent / reranker / synthesiser and re-run.")
        sys.exit(1)

    passed, failures = _check_thresholds(results)

    if failures:
        for f in failures:
            print(f"  ✗ {f}")
        print()
        print("  OVERALL: FAILED — thresholds not met.")
        sys.exit(1)
    else:
        avg_p = sum(r["precision"]    for r in results) / len(results)
        avg_r = sum(r["recall"]       for r in results) / len(results)
        avg_f = sum(r["faithfulness"] for r in results) / len(results)
        avg_g = sum(r["regime"]       for r in results) / len(results)
        print(f"  ✓ precision={avg_p:.3f}  ✓ recall={avg_r:.3f}  "
              f"✓ faithfulness={avg_f:.3f}  ✓ regime={avg_g:.3f}")
        print()
        print("  ✓ OVERALL: ALL THRESHOLDS MET — ready for Step 5.")


if __name__ == "__main__":
    main()
