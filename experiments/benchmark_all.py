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
    for c in ranked_chunks:
        title = c.get("section_title", "").lower().replace(" ", "").replace("(","").replace(")","")
        text  = c.get("text", "").lower()[:300]
        if s in title or s in text:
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

# ---------------------------------------------------------------------------
# Run benchmark
# ---------------------------------------------------------------------------
print("\nInitialising indexes (first query warms up lazy loaders)...")

results = {name: {"recalls": [], "latencies": [], "missed": []} for name, *_ in CONFIGS}

COL = 14

header = f"\n{'GD':6}" + "".join(f"{name:>{COL}}" for name, *_ in CONFIGS)
print(header)
print("-" * (6 + COL * len(CONFIGS)))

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

    print(row)

# Macro recall row
print("-" * (6 + COL * len(CONFIGS)))
macro_row = f"{'MACRO':6}"
for name, *_ in CONFIGS:
    macro = sum(results[name]["recalls"]) / len(results[name]["recalls"])
    macro_row += f"{macro:>{COL}.4f}"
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

# ---------------------------------------------------------------------------
# Per-case missed sections detail
# ---------------------------------------------------------------------------
print("\n--- Missed sections detail (Config D: Dual+MaxSim) ---")
for i, gd in enumerate(GOLDEN_DATASET):
    ms = results["D: Dual+MaxSim"]["missed"][i]
    if ms:
        print(f"  {gd['id']}: missed {ms}")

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
    "",
    "## Recall Results",
    "",
]

recall_header = f"| {'GD':<6} |" + "|".join(f" {name:>16} " for name, *_ in CONFIGS) + "|"
recall_sep    = f"|{'-'*8}|" + "|".join(f"{'-'*18}" for _ in CONFIGS) + "|"
md_lines += [recall_header, recall_sep]

for i, gd in enumerate(GOLDEN_DATASET):
    row = f"| {gd['id']:<6} |"
    for name, *_ in CONFIGS:
        row += f" {results[name]['recalls'][i]:>16.4f} |"
    md_lines.append(row)

macro_row_md = f"| {'**MACRO**':<6} |"
for name, *_ in CONFIGS:
    macro = sum(results[name]["recalls"]) / len(results[name]["recalls"])
    macro_row_md += f" **{macro:.4f}** |"
md_lines += [f"|{'-'*8}|" + "|".join(f"{'-'*18}" for _ in CONFIGS) + "|", macro_row_md, ""]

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

md_lines += ["", "## Key Findings", ""]
best_config = max(CONFIGS, key=lambda x: sum(results[x[0]]["recalls"]) / len(results[x[0]]["recalls"]))
best_recall = sum(results[best_config[0]]["recalls"]) / len(results[best_config[0]]["recalls"])
baseline_recall = sum(results["A: MiniLM+CE"]["recalls"]) / len(results["A: MiniLM+CE"]["recalls"])
improvement = (best_recall - baseline_recall) / baseline_recall * 100

md_lines += [
    f"- **Best config**: `{best_config[0]}` — macro recall {best_recall:.4f}",
    f"- **Improvement over baseline**: +{improvement:.1f}%",
    f"- Baseline macro recall: {baseline_recall:.4f}",
]

out_path = ROOT / "experiments" / "benchmark_results.md"
out_path.write_text("\n".join(md_lines))
print(f"\n✅ Report saved → {out_path}")
