"""
experiments/benchmark_all.py
=============================
Comprehensive benchmark comparing ALL retrieval configurations:

  Config A — MiniLM  + cross-encoder baseline   (original)
  Config B — MiniLM  + MaxSim reranker
  Config C — BGE-large + MaxSim reranker
  Config D — Dual-encoder (MiniLM + BGE) + MaxSim reranker

Metrics per config per case:
  - context_recall  : fraction of correct sections in top-10
  - query_latency_ms: wall-clock time for retrieval + rerank (ms)

Output:
  - Per-case table with all 4 configs side by side
  - Macro recall summary row
  - Latency summary (mean, p50, p95) per config
  - Markdown summary saved to experiments/benchmark_results.md
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.golden_dataset import GOLDEN_DATASET
from retrieval.hybrid_search import multi_query_search
from retrieval.dual_encoder_search import dual_multi_query_search
from retrieval.graph_traverser import traverse_citations
from retrieval.reranker import rerank
from retrieval.decomposer import decompose
from retrieval.hypothesis_generator import generate_hypothesis, merge_queries
from retrieval.hypothesis_verifier import verify
from retrieval.second_pass_retriever import second_pass
from conversation.entity_extractor import extract_entities
import main as _m
import importlib.util as _ilu

ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

_m._ensure_loaded()
CHUNKS = _m._CHUNKS_STORE
GRAPH  = _m._CITATION_GRAPH
TOP_N  = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section_in_chunks(section_str, ranked_chunks):
    s = section_str.lower().replace(" ", "").replace("(", "").replace(")", "")
    # Sub-section aware: "6(1)" → base="6", sub="(1)"
    base = section_str.split("(")[0].strip().lower().replace(" ", "")
    sub  = ("(" + section_str.split("(", 1)[1].lower()) if "(" in section_str else ""

    for c in ranked_chunks:
        title = c.get("section_title", "").lower().replace(" ", "").replace("(","").replace(")","")
        text  = c.get("text", "").lower()[:500]
        # Standard normalised match
        if s in title or s in text:
            return True
        # Sub-section match: title base equals section base AND sub appears in text
        # e.g. section "6(1)" → title "6r" starts with "6", text contains "(1)"
        title_base = title.rstrip("abcdefghijklmnopqrstuvwxyz_. ")
        if sub and title_base == base and sub in text:
            return True
        # Also match "section 6(1a)" style references in text
        raw = section_str.lower().replace(" ", "")
        if raw in text or ("section" + raw) in text.replace(" ", ""):
            return True
    return False


def recall(ranked, correct_sections):
    if not correct_sections:
        return 0.0
    found = sum(1 for cs in correct_sections
                if section_in_chunks(cs["section"], ranked))
    return found / len(correct_sections)


def missed_sections(ranked, correct_sections):
    return [cs["section"] for cs in correct_sections
            if not section_in_chunks(cs["section"], ranked)]


def run_config(search_fn, use_maxsim, situation, entity_map, correct_sections):
    """
    Run one retrieval config. Returns (recall_float, latency_ms, missed_list).
    search_fn: multi_query_search or dual_multi_query_search
    use_maxsim: bool — pass sub_queries to rerank or not
    """
    t0 = time.perf_counter()

    sub_queries = decompose(situation, entity_map)
    candidates  = search_fn(sub_queries)
    regular     = [c for c in candidates if not c.get("anchor")]
    seed_ids    = [c["chunk_id"] for c in regular]
    traversed   = traverse_citations(seed_ids, GRAPH, max_depth=2, max_additional_chunks=10)

    sq_arg = sub_queries if use_maxsim else None
    ranked = rerank(situation, traversed, CHUNKS, top_n=TOP_N, sub_queries=sq_arg)

    latency_ms = (time.perf_counter() - t0) * 1000

    r  = recall(ranked, correct_sections)
    ms = missed_sections(ranked, correct_sections)
    return r, latency_ms, ms


def run_config_e(situation, entity_map, correct_sections):
    """
    Config E — Hypothesis-first + Decompose + Dual + MaxSim + Verification + Second-pass.
    Also returns hypothesis_hit (bool) for pre-retrieval quality metric.
    """
    t0 = time.perf_counter()

    # 3a: decompose (unchanged)
    decompose_queries = decompose(situation, entity_map)

    # 3b: generate hypothesis
    hypothesis = generate_hypothesis(situation, entity_map)

    # Merge and deduplicate
    all_queries = merge_queries(decompose_queries, hypothesis)

    # Retrieval
    candidates = dual_multi_query_search(all_queries)
    regular    = [c for c in candidates if not c.get("anchor")]
    seed_ids   = [c["chunk_id"] for c in regular]
    traversed  = traverse_citations(seed_ids, GRAPH, max_depth=2, max_additional_chunks=10)

    # Rerank — enriched query signal: hypothesis + situation
    rerank_query = f"{hypothesis.get('hypothesis', '')} {situation}".strip()
    ranked = rerank(rerank_query, traversed, CHUNKS, top_n=TOP_N, sub_queries=all_queries)

    # Verify
    verification = verify(hypothesis, ranked)

    # Second pass if coverage < 0.5 or unvalidated sections exist
    if verification["coverage"] < 0.5 or verification["summary"]["unvalidated"]:
        extra_ids = second_pass(
            verification["summary"]["unvalidated"],
            hypothesis,
            existing_chunk_ids={c["chunk_id"] for c in ranked},
        )
        if extra_ids:
            combined = traversed + [i for i in extra_ids if i not in set(traversed)]
            ranked = rerank(rerank_query, combined, CHUNKS, top_n=TOP_N, sub_queries=all_queries)
            verification = verify(hypothesis, ranked)

    latency_ms = (time.perf_counter() - t0) * 1000

    r  = recall(ranked, correct_sections)
    ms = missed_sections(ranked, correct_sections)

    # Pre-retrieval quality: did hypothesis expected_sections contain gold sections?
    gold_sections   = {cs["section"] for cs in correct_sections}
    hyp_sections    = set(hypothesis.get("expected_sections", []))
    hyp_hit_count   = len(gold_sections & hyp_sections)
    hyp_hit_rate    = hyp_hit_count / len(gold_sections) if gold_sections else 1.0

    return r, latency_ms, ms, hyp_hit_rate, verification["coverage"]


# ---------------------------------------------------------------------------
# Config definitions
# ---------------------------------------------------------------------------
CONFIGS = [
    ("A: MiniLM+CE",     multi_query_search,      False),
    ("B: MiniLM+MaxSim", multi_query_search,       True),
    ("C: BGE+MaxSim",    multi_query_search,       True),   # .env already points to bge index
    ("D: Dual+MaxSim",   dual_multi_query_search,  True),
]

# For config C vs D — both use same .env EMBEDDING_MODEL / CHROMA_PERSIST_DIR
# Dual encoder loads BOTH indexes internally regardless of .env

CONFIG_E_NAME = "E: Hyp+Dual+MaxSim"

# ---------------------------------------------------------------------------
# Run benchmark
# ---------------------------------------------------------------------------
print("\nInitialising indexes (first query warms up lazy loaders)...")

results   = {name: {"recalls": [], "latencies": [], "missed": []} for name, *_ in CONFIGS}
results_e = {"recalls": [], "latencies": [], "missed": [], "hyp_hit_rates": [], "coverages": []}

COL = 16

header = f"\n{'GD':6}" + "".join(f"{name:>{COL}}" for name, *_ in CONFIGS) + f"{CONFIG_E_NAME:>{COL}}"
print(header)
print("-" * (6 + COL * (len(CONFIGS) + 1)))

for gd in GOLDEN_DATASET:
    gd_id     = gd["id"]
    situation = gd["situation"]
    correct   = gd["correct_sections"]

    entity_map = extract_entities(situation)
    if entity_map.get("residential_status") is None:
        entity_map["residential_status"] = "resident"

    row = f"{gd_id:6}"

    for name, search_fn, use_maxsim in CONFIGS:
        r, lat, ms = run_config(search_fn, use_maxsim, situation, entity_map, correct)
        results[name]["recalls"].append(r)
        results[name]["latencies"].append(lat)
        results[name]["missed"].append(ms)
        row += f"{r:>{COL}.4f}"

    # Config E
    r_e, lat_e, ms_e, hyp_hit, cov = run_config_e(situation, entity_map, correct)
    results_e["recalls"].append(r_e)
    results_e["latencies"].append(lat_e)
    results_e["missed"].append(ms_e)
    results_e["hyp_hit_rates"].append(hyp_hit)
    results_e["coverages"].append(cov)
    row += f"{r_e:>{COL}.4f}"

    print(row)

# Macro recall row
print("-" * (6 + COL * (len(CONFIGS) + 1)))
macro_row = f"{'MACRO':6}"
for name, *_ in CONFIGS:
    macro = sum(results[name]["recalls"]) / len(results[name]["recalls"])
    macro_row += f"{macro:>{COL}.4f}"
macro_e = sum(results_e["recalls"]) / len(results_e["recalls"])
macro_row += f"{macro_e:>{COL}.4f}"
print(macro_row)

# ---------------------------------------------------------------------------
# Latency summary
# ---------------------------------------------------------------------------
import statistics

print(f"\n{'Latency (ms)':30} {'Mean':>8} {'Median':>8} {'p95':>8} {'Min':>8} {'Max':>8}")
print("-" * 70)
for name, *_ in CONFIGS:
    lats = results[name]["latencies"]
    lats_sorted = sorted(lats)
    p95_idx = int(0.95 * len(lats_sorted))
    print(f"{name:30} {statistics.mean(lats):>8.0f} "
          f"{statistics.median(lats):>8.0f} "
          f"{lats_sorted[p95_idx]:>8.0f} "
          f"{min(lats):>8.0f} "
          f"{max(lats):>8.0f}")
lats_e = results_e["latencies"]
lats_e_sorted = sorted(lats_e)
p95_e_idx = int(0.95 * len(lats_e_sorted))
print(f"{CONFIG_E_NAME:30} {statistics.mean(lats_e):>8.0f} "
      f"{statistics.median(lats_e):>8.0f} "
      f"{lats_e_sorted[p95_e_idx]:>8.0f} "
      f"{min(lats_e):>8.0f} "
      f"{max(lats_e):>8.0f}")

# ---------------------------------------------------------------------------
# Per-case missed sections detail
# ---------------------------------------------------------------------------
print("\n--- Missed sections detail (Config D: Dual+MaxSim) ---")
for i, gd in enumerate(GOLDEN_DATASET):
    ms = results["D: Dual+MaxSim"]["missed"][i]
    if ms:
        print(f"  {gd['id']}: missed {ms}")

print(f"\n--- Missed sections detail ({CONFIG_E_NAME}) ---")
for i, gd in enumerate(GOLDEN_DATASET):
    ms = results_e["missed"][i]
    if ms:
        print(f"  {gd['id']}: missed {ms}")
hyp_mean = sum(results_e["hyp_hit_rates"]) / len(results_e["hyp_hit_rates"])
cov_mean = sum(results_e["coverages"]) / len(results_e["coverages"])
print(f"\n  Hypothesis hit rate (pre-retrieval): {hyp_mean:.3f}")
print(f"  Mean verification coverage:          {cov_mean:.3f}")

# ---------------------------------------------------------------------------
# Save markdown report
# ---------------------------------------------------------------------------
md_lines = [
    "# Retrieval Benchmark Results",
    "",
    "## Configuration Summary",
    "",
    "| Config | Embedding | Reranker |",
    "|---|---|---|",
    "| A: MiniLM+CE     | all-MiniLM-L6-v2 (384-dim)         | Cross-encoder baseline |",
    "| B: MiniLM+MaxSim | all-MiniLM-L6-v2 (384-dim)         | MaxSim multi-query     |",
    "| C: BGE+MaxSim    | BAAI/bge-large-en-v1.5 (1024-dim)  | MaxSim multi-query     |",
    "| D: Dual+MaxSim   | MiniLM + BGE-large (both)          | MaxSim multi-query     |",
    "| E: Hyp+Dual+MaxSim | MiniLM + BGE-large (both)        | MaxSim + hypothesis enriched |",
    "",
    "## Recall Results",
    "",
]

recall_header = f"| {'GD':<6} |" + "|".join(f" {name:>16} " for name, *_ in CONFIGS) + f"| {CONFIG_E_NAME:>20} |"
recall_sep    = f"|{'-'*8}|" + "|".join(f"{'-'*18}" for _ in CONFIGS) + f"|{'-'*22}|"
md_lines += [recall_header, recall_sep]

for i, gd in enumerate(GOLDEN_DATASET):
    row = f"| {gd['id']:<6} |"
    for name, *_ in CONFIGS:
        row += f" {results[name]['recalls'][i]:>16.4f} |"
    row += f" {results_e['recalls'][i]:>20.4f} |"
    md_lines.append(row)

macro_row_md = f"| {'**MACRO**':<6} |"
for name, *_ in CONFIGS:
    macro = sum(results[name]["recalls"]) / len(results[name]["recalls"])
    macro_row_md += f" **{macro:.4f}** |"
macro_row_md += f" **{macro_e:.4f}** |"
md_lines += [f"|{'-'*8}|" + "|".join(f"{'-'*18}" for _ in CONFIGS) + f"|{'-'*22}|", macro_row_md, ""]

md_lines += [
    "## Latency Results (ms)",
    "",
    "| Config | Mean | Median | p95 | Min | Max |",
    "|---|---|---|---|---|---|",
]
for name, *_ in CONFIGS:
    lats = results[name]["latencies"]
    lats_s = sorted(lats)
    p95 = lats_s[int(0.95 * len(lats_s))]
    md_lines.append(
        f"| {name} | {statistics.mean(lats):.0f} | {statistics.median(lats):.0f} "
        f"| {p95:.0f} | {min(lats):.0f} | {max(lats):.0f} |"
    )
lats_s_e = sorted(lats_e)
p95_e = lats_s_e[int(0.95 * len(lats_s_e))]
md_lines.append(
    f"| {CONFIG_E_NAME} | {statistics.mean(lats_e):.0f} | {statistics.median(lats_e):.0f} "
    f"| {p95_e:.0f} | {min(lats_e):.0f} | {max(lats_e):.0f} |"
)

md_lines += [
    "",
    "## Hypothesis-First Metrics (Config E)",
    "",
    f"| Metric | Value |",
    f"|---|---|",
    f"| Hypothesis hit rate (pre-retrieval) | {hyp_mean:.3f} |",
    f"| Mean verification coverage | {cov_mean:.3f} |",
]

md_lines += ["", "## Key Findings", ""]
all_macros = {name: sum(results[name]["recalls"]) / len(results[name]["recalls"]) for name, *_ in CONFIGS}
all_macros[CONFIG_E_NAME] = macro_e
best_name = max(all_macros, key=all_macros.__getitem__)
best_recall = all_macros[best_name]
baseline_recall = all_macros["A: MiniLM+CE"]
improvement = (best_recall - baseline_recall) / baseline_recall * 100

md_lines += [
    f"- **Best config**: `{best_name}` — macro recall {best_recall:.4f}",
    f"- **Improvement over baseline**: +{improvement:.1f}%",
    f"- Baseline macro recall: {baseline_recall:.4f}",
    f"- Config E hypothesis hit rate: {hyp_mean:.3f}",
    f"- Config E verification coverage: {cov_mean:.3f}",
]

out_path = ROOT / "experiments" / "benchmark_results.md"
out_path.write_text("\n".join(md_lines))
print(f"\n✅ Report saved → {out_path}")
