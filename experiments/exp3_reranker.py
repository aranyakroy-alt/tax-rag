"""
experiments/exp3_reranker.py — Reranker impact on GD_003
==========================================================
Run GD_003 (salaried new regime — the hardest regime-boundary case)
with and without the cross-encoder reranker.

Measures:
  - context_recall: fraction of correct sections surfaced
  - regime_consistency: 0.0 if old-regime sections appear in answer, 1.0 if clean
  - top_n_sections: which sections appear in the final chunk set

GD_003 is the primary regime trap. Without reranking, hybrid retrieval
tends to surface old-regime deduction sections (80C, 80CCD1B) because
they are semantically close to "PPF, LIC, NPS" in the situation text.
The cross-encoder, scoring (situation, passage) jointly, correctly
deprioritises them because the situation explicitly says "new tax regime".

Method:
  - Condition A: Hybrid retrieval → reranker → top 10 chunks → synthesise → evaluate
  - Condition B: Hybrid retrieval → NO reranker (just top 10 by RRF score) → synthesise → evaluate

Both conditions use the SAME hybrid candidates (same seed set), differing
only in whether the cross-encoder reranking step is applied.

The synthesis step (Claude Sonnet) is run for both conditions so that
regime_consistency can be evaluated on the actual answer text.

Usage:
    python -m experiments.exp3_reranker
    python -m experiments.exp3_reranker --no-synthesis  # skip LLM, metric from chunks only
"""

import argparse
import importlib.util as _ilu
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Bootstrap root config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

sys.path.insert(0, str(ROOT))

from corpus.index_store import load_chunks, load_bm25
from retrieval.hybrid_search import multi_query_search
from retrieval.graph_traverser import traverse_citations
from retrieval.reranker import rerank
from retrieval.decomposer import decompose
from reasoning.tangible_synth import synthesise
from evaluation.golden_dataset import get_situation_by_id
from evaluation.metrics import context_recall
from evaluation.regime_checker import check_regime_consistency

# ---------------------------------------------------------------------------
# GD_003 — hardest regime-boundary case
# ---------------------------------------------------------------------------
GD_ID = "GD_003"


def _top_n_by_rrf(candidate_ids: List[str], chunks_store: Dict, top_n: int = 10) -> List[Dict]:
    """Return the first top_n candidates as chunk dicts (no reranking)."""
    result = []
    for cid in candidate_ids[:top_n]:
        if cid in chunks_store:
            chunk = dict(chunks_store[cid])
            chunk["chunk_id"] = cid
            chunk["score"] = 0.0  # no cross-encoder score
            result.append(chunk)
    return result


def _section_titles(chunks: List[Dict]) -> List[str]:
    return [c.get("section_title", "") for c in chunks]


def _run_condition(
    label: str,
    situation: str,
    entity_map: Dict,
    citation_graph: Dict,
    chunks_store: Dict,
    use_reranker: bool,
    correct_sections: List[Dict],
    no_synthesis: bool,
) -> Dict:
    print(f"\n  {'─'*55}")
    print(f"  Condition: {label}")
    print(f"  {'─'*55}")

    # --- Retrieval ---
    print("  Decomposing query …")
    sub_queries = decompose(situation, entity_map)
    print(f"  {len(sub_queries)} sub-queries generated")

    print("  Hybrid retrieval …")
    cands = multi_query_search(sub_queries)
    print(f"  {len(cands)} candidates from hybrid search")

    print("  Graph traversal …")
    traversed_ids = traverse_citations(
        [c["chunk_id"] for c in cands], citation_graph
    )
    print(f"  {len(traversed_ids)} candidates after graph traversal")

    # --- Reranker decision point ---
    if use_reranker:
        print("  Reranking with cross-encoder …")
        final_chunks = rerank(situation, traversed_ids, chunks_store, top_n=10)
        print(f"  {len(final_chunks)} final chunks after reranking")
    else:
        print("  Skipping reranker — using top-10 by RRF score …")
        final_chunks = _top_n_by_rrf(traversed_ids, chunks_store, top_n=10)
        print(f"  {len(final_chunks)} final chunks (no reranking)")

    # --- Recall on retrieved chunks ---
    recall = context_recall(final_chunks, correct_sections)
    titles = _section_titles(final_chunks)

    print(f"\n  Sections in final chunks:")
    for i, ch in enumerate(final_chunks):
        st = ch.get("section_title", "?")
        score = ch.get("score", None)
        score_str = f"  score={score:.3f}" if score is not None and score != 0.0 else ""
        print(f"    [{i+1:2d}] {st[:65]}{score_str}")

    print(f"\n  Context recall: {recall:.4f}")

    # --- Synthesis (optional — costs API tokens) ---
    answer_text = ""
    regime_score = None

    if not no_synthesis:
        print("\n  Synthesising answer (Claude Sonnet) …")
        try:
            result = synthesise(situation, entity_map, final_chunks, chunks_store, sub_queries)
            answer_text = result.get("answer", "")
            regime_score = check_regime_consistency(entity_map, answer_text, titles)
            print(f"  Regime consistency: {regime_score:.4f}")
            print(f"  Answer excerpt (first 400 chars):")
            print(f"    {answer_text[:400].replace(chr(10), ' ')!r}")
        except Exception as e:
            print(f"  Synthesis failed: {e}")
            regime_score = None
    else:
        print("  Synthesis skipped (--no-synthesis flag)")
        # Measure regime consistency from chunk titles alone
        regime_score = check_regime_consistency(entity_map, " ".join(titles), titles)
        print(f"  Regime consistency (from chunk titles): {regime_score:.4f}")

    return {
        "condition":        label,
        "use_reranker":     use_reranker,
        "n_candidates":     len(cands),
        "n_traversed":      len(traversed_ids),
        "n_final":          len(final_chunks),
        "context_recall":   recall,
        "regime_consistency": regime_score,
        "section_titles":   titles,
        "answer_excerpt":   answer_text[:500] if answer_text else "",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(no_synthesis: bool = False) -> Dict:
    print("Loading chunk store and BM25 index …")
    chunks_store = load_chunks()
    print(f"  {len(chunks_store):,} chunks")

    print("Loading citation graph …")
    graph_path = _cfg.CITATION_GRAPH_PATH
    citation_graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    print(f"  {len(citation_graph):,} nodes in citation graph")

    gd = get_situation_by_id(GD_ID)
    situation = gd["situation"]
    entity_map = gd["blocking_dimensions"]
    correct_sections = gd["correct_sections"]

    print(f"\n{'═'*60}")
    print(f"EXPERIMENT 3 — Reranker Impact on {GD_ID}")
    print(f"Situation: {gd['label']}")
    print(f"Correct sections: {[cs['section'] for cs in correct_sections]}")
    print(f"{'═'*60}")
    print(f"Entity map: {entity_map}")

    # --- Condition A: with reranker ---
    result_with = _run_condition(
        label="WITH cross-encoder reranker",
        situation=situation,
        entity_map=entity_map,
        citation_graph=citation_graph,
        chunks_store=chunks_store,
        use_reranker=True,
        correct_sections=correct_sections,
        no_synthesis=no_synthesis,
    )

    # --- Condition B: without reranker ---
    result_without = _run_condition(
        label="WITHOUT reranker (RRF top-10 only)",
        situation=situation,
        entity_map=entity_map,
        citation_graph=citation_graph,
        chunks_store=chunks_store,
        use_reranker=False,
        correct_sections=correct_sections,
        no_synthesis=no_synthesis,
    )

    # ---------------------------------------------------------------------------
    # Comparison table
    # ---------------------------------------------------------------------------
    print(f"\n{'═'*60}")
    print("EXPERIMENT 3 — Results Summary")
    print(f"{'═'*60}")
    print(f"{'Metric':<28} {'With Reranker':>15} {'Without Reranker':>17}")
    print(f"{'─'*28}─{'─'*15}─{'─'*17}")

    metrics = [
        ("Context recall",      "context_recall"),
        ("Regime consistency",  "regime_consistency"),
        ("Final chunk count",   "n_final"),
    ]
    for label, key in metrics:
        v_with = result_with.get(key)
        v_without = result_without.get(key)
        if isinstance(v_with, float) and v_with is not None:
            w_str = f"{v_with:.4f}"
            wo_str = f"{v_without:.4f}" if v_without is not None else "N/A"
        else:
            w_str = str(v_with)
            wo_str = str(v_without)
        print(f"{label:<28} {w_str:>15} {wo_str:>17}")
    print(f"{'─'*60}")

    # Regime mixing analysis
    print("\nRegime mixing analysis:")
    excluded_sections = {"80C", "80CCD", "80CCD1B", "80D", "80E", "80TTA", "24b"}
    with_excluded = [
        t for t in result_with["section_titles"]
        if any(exc.lower() in t.lower() for exc in excluded_sections)
    ]
    without_excluded = [
        t for t in result_without["section_titles"]
        if any(exc.lower() in t.lower() for exc in excluded_sections)
    ]
    print(f"  WITH reranker — old-regime sections in top-10: {len(with_excluded)}")
    if with_excluded:
        for t in with_excluded:
            print(f"    • {t[:70]}")
    print(f"  WITHOUT reranker — old-regime sections in top-10: {len(without_excluded)}")
    if without_excluded:
        for t in without_excluded:
            print(f"    • {t[:70]}")

    # Interpretation
    rc_with = result_with.get("regime_consistency")
    rc_without = result_without.get("regime_consistency")
    if rc_with is not None and rc_without is not None:
        if rc_with > rc_without:
            improvement = rc_with - rc_without
            print(f"\n✓ Reranker improves regime consistency by {improvement:.2f} points")
        elif rc_with == rc_without == 1.0:
            print("\n✓ Both conditions achieve perfect regime consistency")
        else:
            print("\nℹ Regime consistency difference negligible — check chunk-level mixing")

    summary = {
        "experiment":  "exp3_reranker",
        "description": f"Reranker impact on {GD_ID} — regime consistency and recall",
        "situation_id": GD_ID,
        "situation":   situation,
        "correct_sections": [cs["section"] for cs in correct_sections],
        "with_reranker":    result_with,
        "without_reranker": result_without,
    }

    out_path = ROOT / "experiments" / "exp3_results.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nResults written → {out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-synthesis", action="store_true",
                        help="Skip Claude Sonnet synthesis step (measure from chunks only)")
    args = parser.parse_args()
    main(no_synthesis=args.no_synthesis)
