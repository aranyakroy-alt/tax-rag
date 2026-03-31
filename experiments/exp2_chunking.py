"""
experiments/exp2_chunking.py — Chunking strategy ablation
===========================================================
Compare context recall for GD_001, GD_004, and GD_008 across
three chunking strategies:

  Strategy 1 — Fixed 512-token naive baseline
    Plain word-count sliding window, 512 tokens, 64-token overlap.
    No legal structure awareness, no merge, no context headers.
    Mimics what a naive RAG tutorial would produce.

  Strategy 2 — Structure-aware only (L1 splits)
    Split only at CHAPTER / Section / Rule boundaries (L1 regex).
    No L2 clause splits, no L3 sentence hard-splits, no tiny-merge.
    Produces larger chunks that preserve section integrity but may
    exceed the token budget significantly.

  Strategy 3 — Full three-level pipeline (current production)
    L1 → L2 (clause boundary) → L3 (sentence hard-split) → merge tiny.
    This is the production configuration — used as the reference.

For each strategy:
  - Re-chunk the raw PDFs for docs referenced by GD_001, GD_004, GD_008
  - Build a fresh ChromaDB collection (all-MiniLM-L6-v2 embeddings)
  - Run simple dense-only retrieval (no BM25, no reranker) — isolates
    the chunking effect
  - Measure context_recall per situation
  - Report comparison table

Raw PDFs required: corpus/raw/*.pdf (must be fetched).

Usage:
    python -m experiments.exp2_chunking
"""

import importlib.util as _ilu
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.utils import embedding_functions

# ---------------------------------------------------------------------------
# Bootstrap root config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

sys.path.insert(0, str(ROOT))

from evaluation.golden_dataset import GOLDEN_DATASET, get_situation_by_id
from evaluation.metrics import context_recall

# ---------------------------------------------------------------------------
# Situations to test
# ---------------------------------------------------------------------------
TARGET_IDS = ["GD_001", "GD_004", "GD_008"]

# Docs needed (all situations in TARGET_IDS pull from the IT Act corpus)
# We rechunk ALL available docs for each strategy to keep the index realistic.
# ---------------------------------------------------------------------------
CORPUS_RAW_DIR = _cfg.CORPUS_RAW_DIR
CORPUS_PROCESSED_DIR = _cfg.CORPUS_PROCESSED_DIR
EMBEDDING_MODEL = _cfg.EMBEDDING_MODEL

COLLECTION_NAME = "exp2_chunking_test"
BATCH_SIZE = 256
DENSE_TOP_K = 20   # retrieve more since no reranker
FIXED_TOKENS = 512
FIXED_OVERLAP = 64


# ---------------------------------------------------------------------------
# Strategy 1 — Fixed 512-token naive chunker
# ---------------------------------------------------------------------------
def _tok(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def _fixed_chunks(doc_id: str, text: str) -> List[Dict]:
    """Split into fixed 512-token windows with 64-token overlap."""
    words = text.split()
    step = FIXED_TOKENS - FIXED_OVERLAP
    results = []
    idx = 0
    chunk_idx = 0
    while idx < len(words):
        window = words[idx : idx + FIXED_TOKENS]
        piece = " ".join(window).strip()
        if piece:
            results.append({
                "chunk_id":       f"{doc_id}_F{chunk_idx:04d}",
                "doc_id":         doc_id,
                "section_title":  f"{doc_id} chunk {chunk_idx}",
                "context_header": "",
                "text":           piece,
                "token_count":    _tok(piece),
                "page_start":     0,
                "page_end":       0,
                "chunking_level": 99,  # marker for fixed chunking
            })
            chunk_idx += 1
        idx += step
    return results


# ---------------------------------------------------------------------------
# Strategy 2 — Structure-aware only (L1 splits, no L2/L3/merge)
# ---------------------------------------------------------------------------
# Import L1 regex from ingestion
from corpus.ingestion import _L1_SPLIT, _clean_text, _extract


def _structure_only_chunks(doc_id: str, pdf_path: Path) -> List[Dict]:
    """L1-only: split at CHAPTER/Section boundaries, no further splitting."""
    full_text, _ = _extract(pdf_path)
    full_text = _clean_text(doc_id, full_text)

    spans = []
    for m in _L1_SPLIT.finditer(full_text):
        spans.append((m.start(), m.group(0).strip()))

    results = []
    if not spans:
        return [{
            "chunk_id":       f"{doc_id}_S0000",
            "doc_id":         doc_id,
            "section_title":  doc_id,
            "context_header": "",
            "text":           full_text.strip(),
            "token_count":    _tok(full_text),
            "page_start":     0,
            "page_end":       0,
            "chunking_level": 1,
        }]

    if spans[0][0] > 0:
        pre = full_text[: spans[0][0]].strip()
        if pre and _tok(pre) >= 30:
            results.append({
                "chunk_id":       f"{doc_id}_S9999",
                "doc_id":         doc_id,
                "section_title":  "Preamble",
                "context_header": "",
                "text":           pre,
                "token_count":    _tok(pre),
                "page_start":     0,
                "page_end":       0,
                "chunking_level": 1,
            })

    for i, (start, title) in enumerate(spans):
        end = spans[i + 1][0] if i + 1 < len(spans) else len(full_text)
        chunk_text = full_text[start:end].strip()
        if not chunk_text or _tok(chunk_text) < 20:
            continue
        results.append({
            "chunk_id":       f"{doc_id}_S{i:04d}",
            "doc_id":         doc_id,
            "section_title":  title[:120],
            "context_header": "",
            "text":           chunk_text,
            "token_count":    _tok(chunk_text),
            "page_start":     0,
            "page_end":       0,
            "chunking_level": 1,
        })

    return results


# ---------------------------------------------------------------------------
# Strategy 3 — Full three-level pipeline (production)
# ---------------------------------------------------------------------------
def _production_chunks(doc_id: str) -> List[Dict]:
    """Load the already-processed production chunks for this doc."""
    path = CORPUS_PROCESSED_DIR / f"{doc_id}_chunks.jsonl"
    if not path.exists():
        return []
    results = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            results.append(json.loads(line))
    return results


# ---------------------------------------------------------------------------
# Collect all docs from processed dir (rechunk for strategies 1 and 2)
# ---------------------------------------------------------------------------
def _available_docs() -> List[Tuple[str, Path]]:
    docs = []
    for path in sorted(CORPUS_RAW_DIR.glob("*.pdf")):
        doc_id = path.stem
        docs.append((doc_id, path))
    return docs


# ---------------------------------------------------------------------------
# Build ChromaDB collection from a list of chunk dicts
# ---------------------------------------------------------------------------
def _build_collection_from_chunks(
    chunks: List[Dict],
    tmp_dir: Path,
    collection_suffix: str,
) -> "chromadb.Collection":
    coll_dir = tmp_dir / collection_suffix
    coll_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(coll_dir))

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    total = len(chunks)
    print(f"      Indexing {total:,} chunks …", end="", flush=True)
    t0 = time.time()

    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        documents = [
            c.get("context_header", "") + "\n\n" + c["text"]
            if c.get("context_header") else c["text"]
            for c in batch
        ]
        ids = [c["chunk_id"] for c in batch]
        metadatas = [
            {
                "chunk_id":      c["chunk_id"],
                "section_title": c.get("section_title", ""),
                "doc_id":        c.get("doc_id", ""),
                "token_count":   c.get("token_count", 0),
            }
            for c in batch
        ]
        collection.upsert(documents=documents, ids=ids, metadatas=metadatas)

    print(f" done in {time.time() - t0:.1f}s")
    return collection


# ---------------------------------------------------------------------------
# Retrieve + evaluate for one situation against a collection
# ---------------------------------------------------------------------------
def _eval_situation(
    gd: Dict,
    collection,
    chunk_store: Dict,
    top_k: int = DENSE_TOP_K,
) -> float:
    situation = gd["situation"]
    correct_sections = gd["correct_sections"]

    result = collection.query(query_texts=[situation], n_results=min(top_k, collection.count()))
    candidate_ids = result["ids"][0]

    retrieved_chunks = [chunk_store[cid] for cid in candidate_ids if cid in chunk_store]
    return context_recall(retrieved_chunks, correct_sections)


# ---------------------------------------------------------------------------
# Strategy runners
# ---------------------------------------------------------------------------
def _run_strategy_fixed(docs: List[Tuple[str, Path]], tmp_dir: Path) -> Tuple[List[Dict], Dict]:
    print("  [Strategy 1] Fixed 512-token naive …")
    all_chunks: List[Dict] = []
    for doc_id, pdf_path in docs:
        full_text, _ = _extract(pdf_path)
        full_text = _clean_text(doc_id, full_text)
        chunks = _fixed_chunks(doc_id, full_text)
        all_chunks.extend(chunks)
        print(f"    {doc_id}: {len(chunks)} fixed chunks")
    chunk_store = {c["chunk_id"]: c for c in all_chunks}
    return all_chunks, chunk_store


def _run_strategy_structure(docs: List[Tuple[str, Path]], tmp_dir: Path) -> Tuple[List[Dict], Dict]:
    print("  [Strategy 2] Structure-aware (L1 only) …")
    all_chunks: List[Dict] = []
    for doc_id, pdf_path in docs:
        chunks = _structure_only_chunks(doc_id, pdf_path)
        all_chunks.extend(chunks)
        toks = [c["token_count"] for c in chunks]
        print(f"    {doc_id}: {len(chunks)} L1 chunks, max_tok={max(toks) if toks else 0}")
    chunk_store = {c["chunk_id"]: c for c in all_chunks}
    return all_chunks, chunk_store


def _run_strategy_production(tmp_dir: Path) -> Tuple[List[Dict], Dict]:
    print("  [Strategy 3] Full three-level pipeline (production) …")
    all_chunks: List[Dict] = []
    for path in sorted(CORPUS_PROCESSED_DIR.glob("*_chunks.jsonl")):
        doc_id = path.stem.replace("_chunks", "")
        doc_chunks = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                doc_chunks.append(json.loads(line))
        all_chunks.extend(doc_chunks)
        print(f"    {doc_id}: {len(doc_chunks)} production chunks")
    chunk_store = {c["chunk_id"]: c for c in all_chunks}
    return all_chunks, chunk_store


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> Dict:
    tmp_dir = ROOT / "experiments" / "_tmp_exp2_chroma"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    target_gds = [get_situation_by_id(gid) for gid in TARGET_IDS]

    print(f"\nExperiment 2 — Chunking Ablation")
    print(f"Situations: {TARGET_IDS}")

    # Get available raw PDFs
    docs = _available_docs()
    if not docs:
        print("ERROR: No PDFs found in corpus/raw/. Run fetcher first.", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(docs)} raw PDFs: {[d[0] for d in docs]}")

    strategies = [
        {
            "id":     "fixed_512",
            "label":  "Fixed 512-token naive baseline",
            "short":  "Fixed-512",
        },
        {
            "id":     "structure_l1",
            "label":  "Structure-aware L1 only",
            "short":  "L1-only",
        },
        {
            "id":     "full_pipeline",
            "label":  "Full three-level pipeline (production)",
            "short":  "Full",
        },
    ]

    all_results = []

    for strategy in strategies:
        sid = strategy["id"]
        print(f"\n{'─'*60}")
        print(f"  {strategy['label']}")
        print(f"{'─'*60}")

        # Build chunks
        if sid == "fixed_512":
            all_chunks, chunk_store = _run_strategy_fixed(docs, tmp_dir)
        elif sid == "structure_l1":
            all_chunks, chunk_store = _run_strategy_structure(docs, tmp_dir)
        else:
            all_chunks, chunk_store = _run_strategy_production(tmp_dir)

        print(f"  Total chunks: {len(all_chunks):,}")
        toks = [c["token_count"] for c in all_chunks]
        print(f"  Token stats: min={min(toks)}, max={max(toks)}, "
              f"avg={sum(toks)//len(toks)}, "
              f"p95={sorted(toks)[int(len(toks)*0.95)]}")

        # Build index
        collection = _build_collection_from_chunks(all_chunks, tmp_dir, sid)

        # Evaluate target situations
        per_situation = []
        for gd in target_gds:
            recall = _eval_situation(gd, collection, chunk_store)
            per_situation.append({
                "id":      gd["id"],
                "label":   gd["label"],
                "recall":  recall,
            })
            print(f"    {gd['id']}: recall={recall:.2f}  ({gd['label'][:45]})")

        macro = sum(s["recall"] for s in per_situation) / len(per_situation)
        print(f"  → Macro recall ({', '.join(TARGET_IDS)}): {macro:.4f}")

        all_results.append({
            "strategy_id":    sid,
            "strategy_label": strategy["label"],
            "strategy_short": strategy["short"],
            "total_chunks":   len(all_chunks),
            "token_stats": {
                "min": min(toks),
                "max": max(toks),
                "avg": sum(toks) // len(toks),
                "p95": sorted(toks)[int(len(toks) * 0.95)],
            },
            "macro_recall":   macro,
            "per_situation":  per_situation,
        })

    # ---------------------------------------------------------------------------
    # Summary table
    # ---------------------------------------------------------------------------
    print(f"\n{'═'*65}")
    print("EXPERIMENT 2 — Chunking Strategy Ablation (Context Recall)")
    print(f"Situations evaluated: {', '.join(TARGET_IDS)}")
    print(f"{'═'*65}")
    print(f"{'Strategy':<36} {'Chunks':>7} {'Macro Recall':>12}")
    print(f"{'─'*36}─{'─'*7}─{'─'*12}")
    for r in all_results:
        marker = " ◀ prod" if r["strategy_id"] == "full_pipeline" else ""
        print(f"{r['strategy_label']:<36} {r['total_chunks']:>7,} "
              f"{r['macro_recall']:>12.4f}{marker}")
    print(f"{'─'*65}")

    # Per-situation breakdown
    print(f"\nPer-situation recall:")
    print(f"{'':25}", end="")
    for r in all_results:
        print(f"  {r['strategy_short']:>8}", end="")
    print()
    for i, gid in enumerate(TARGET_IDS):
        print(f"  {gid:<23}", end="")
        for r in all_results:
            val = r["per_situation"][i]["recall"]
            print(f"  {val:>8.2f}", end="")
        print()

    # Naive vs full comparison
    naive = next(r for r in all_results if r["strategy_id"] == "fixed_512")
    full = next(r for r in all_results if r["strategy_id"] == "full_pipeline")
    loss = naive["macro_recall"] - full["macro_recall"]
    pct_loss = loss / full["macro_recall"] * 100 if full["macro_recall"] > 0 else 0
    print(f"\nNaive vs Full pipeline recall loss: {loss:+.4f} ({pct_loss:+.1f}%)")
    if pct_loss <= -10:
        print(f"✓ Three-level pipeline beats naive by ≥10% — design justified")
    else:
        print(f"ℹ Gap: {pct_loss:.1f}% (corpus may already be structurally clean)")

    summary = {
        "experiment":  "exp2_chunking",
        "description": "Chunking strategy ablation — context recall on GD_001, GD_004, GD_008",
        "situations":  TARGET_IDS,
        "results":     all_results,
    }

    out_path = ROOT / "experiments" / "exp2_results.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nResults written → {out_path}")
    return summary


if __name__ == "__main__":
    main()
