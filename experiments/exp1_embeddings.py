"""
experiments/exp1_embeddings.py — Embedding model comparison
=============================================================
Compare context recall on all 10 golden situations using three
embedding models:
  1. all-MiniLM-L6-v2   — 22MB, current production model
  2. all-mpnet-base-v2  — 420MB, higher capacity bi-encoder
  3. text-embedding-3-small — OpenAI API (requires OPENAI_API_KEY)

For each model:
  - Build a FRESH ChromaDB collection in a temp directory
  - Run hybrid retrieval (dense + BM25 RRF) on all 10 golden situations
  - Measure context_recall against known correct_sections
  - Report per-situation scores and macro-average

BM25 index is shared across all models (sparse index is model-independent).
Context headers are preserved from the production chunk store.

Usage:
    python -m experiments.exp1_embeddings
    python -m experiments.exp1_embeddings --skip-openai   # skip API model

Output: JSON summary + printed table
"""

import argparse
import importlib.util as _ilu
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Bootstrap root config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

sys.path.insert(0, str(ROOT))

from corpus.index_store import load_chunks, load_bm25
from evaluation.golden_dataset import GOLDEN_DATASET
from evaluation.metrics import context_recall

# ---------------------------------------------------------------------------
# Models to compare
# ---------------------------------------------------------------------------
MODELS = [
    {
        "id":    "minilm",
        "name":  "all-MiniLM-L6-v2",
        "label": "all-MiniLM-L6-v2 (22MB, current)",
        "type":  "sentence_transformer",
    },
    {
        "id":    "mpnet",
        "name":  "all-mpnet-base-v2",
        "label": "all-mpnet-base-v2 (420MB)",
        "type":  "sentence_transformer",
    },
    {
        "id":    "openai_small",
        "name":  "text-embedding-3-small",
        "label": "OpenAI text-embedding-3-small (API)",
        "type":  "openai",
    },
]

COLLECTION_NAME = "exp1_income_tax"
BATCH_SIZE = 256
DENSE_TOP_K = 10
SPARSE_TOP_K = 10
MAX_CANDIDATES = 40
RRF_K = 60


# ---------------------------------------------------------------------------
# RRF merge (copied from hybrid_search to keep experiments self-contained)
# ---------------------------------------------------------------------------
def _rrf_merge(dense_ids: List[str], sparse_ids: List[str], k: int = RRF_K) -> List[str]:
    scores: Dict[str, float] = {}
    for rank, cid in enumerate(dense_ids):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    for rank, cid in enumerate(sparse_ids):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


# ---------------------------------------------------------------------------
# Build a fresh ChromaDB collection for a given embedding model
# ---------------------------------------------------------------------------
def _build_collection(
    model_info: Dict,
    chunks: Dict,
    tmp_dir: Path,
    openai_api_key: Optional[str] = None,
) -> "chromadb.Collection":
    coll_dir = tmp_dir / model_info["id"]
    coll_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(coll_dir))

    # Delete previous run if exists
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    if model_info["type"] == "sentence_transformer":
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_info["name"]
        )
    elif model_info["type"] == "openai":
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY not set — cannot use OpenAI embeddings")
        ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_api_key,
            model_name=model_info["name"],
        )
    else:
        raise ValueError(f"Unknown model type: {model_info['type']}")

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    chunk_list = list(chunks.values())
    total = len(chunk_list)
    print(f"    Indexing {total:,} chunks …", end="", flush=True)
    t0 = time.time()

    for i in range(0, total, BATCH_SIZE):
        batch = chunk_list[i : i + BATCH_SIZE]
        documents = [
            c.get("context_header", "") + "\n\n" + c["text"] for c in batch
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

    elapsed = time.time() - t0
    print(f" done in {elapsed:.1f}s")
    return collection


# ---------------------------------------------------------------------------
# Dense retrieval for a single query against a collection
# ---------------------------------------------------------------------------
def _dense_ranked(collection, query: str, top_k: int) -> List[str]:
    result = collection.query(query_texts=[query], n_results=top_k)
    return result["ids"][0]


# ---------------------------------------------------------------------------
# Hybrid retrieval (dense + BM25 RRF) for a situation
# ---------------------------------------------------------------------------
def _hybrid_retrieve(
    situation: str,
    collection,
    bm25: BM25Okapi,
    bm25_ids: List[str],
    top_k: int = DENSE_TOP_K,
) -> List[str]:
    dense_ids = _dense_ranked(collection, situation, top_k)
    tokens = situation.lower().split()
    bm25_scores = bm25.get_scores(tokens)
    sparse_ranked = sorted(
        ((i, s) for i, s in enumerate(bm25_scores) if s > 0),
        key=lambda x: x[1],
        reverse=True,
    )[:SPARSE_TOP_K]
    sparse_ids = [bm25_ids[i] for i, _ in sparse_ranked]
    merged = _rrf_merge(dense_ids, sparse_ids)
    return merged[:MAX_CANDIDATES]


# ---------------------------------------------------------------------------
# Evaluate one model over all 10 situations
# ---------------------------------------------------------------------------
def _evaluate_model(
    model_info: Dict,
    chunks: Dict,
    bm25: BM25Okapi,
    bm25_ids: List[str],
    tmp_dir: Path,
    openai_api_key: Optional[str],
    skip_openai: bool,
) -> Optional[Dict]:
    if model_info["type"] == "openai" and skip_openai:
        print(f"  Skipping {model_info['label']} (--skip-openai flag)")
        return None

    if model_info["type"] == "openai" and not openai_api_key:
        print(f"  Skipping {model_info['label']} (OPENAI_API_KEY not set)")
        return None

    print(f"\n{'─'*60}")
    print(f"  Model: {model_info['label']}")
    print(f"{'─'*60}")

    print("  Building index …")
    try:
        collection = _build_collection(model_info, chunks, tmp_dir, openai_api_key)
    except Exception as e:
        print(f"  ERROR building index: {e}")
        return None

    per_situation: List[Dict] = []
    print("  Evaluating 10 golden situations …")

    for gd in GOLDEN_DATASET:
        gd_id = gd["id"]
        situation = gd["situation"]
        correct_sections = gd["correct_sections"]

        candidate_ids = _hybrid_retrieve(situation, collection, bm25, bm25_ids)

        # Build chunk dicts for metric computation
        retrieved_chunks = [chunks[cid] for cid in candidate_ids if cid in chunks]

        recall = context_recall(retrieved_chunks, correct_sections)
        per_situation.append({
            "id": gd_id,
            "label": gd["label"],
            "recall": recall,
            "n_correct": len(correct_sections),
            "n_retrieved": len(retrieved_chunks),
        })
        print(f"    {gd_id}: recall={recall:.2f}  ({gd['label'][:45]})")

    macro_recall = sum(s["recall"] for s in per_situation) / len(per_situation)
    print(f"  → Macro-average recall: {macro_recall:.4f}")

    return {
        "model_id":     model_info["id"],
        "model_label":  model_info["label"],
        "macro_recall": macro_recall,
        "per_situation": per_situation,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(skip_openai: bool = False) -> Dict:
    import os

    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    if not openai_api_key:
        skip_openai = True

    tmp_dir = ROOT / "experiments" / "_tmp_exp1_chroma"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("Loading production chunk store …")
    chunks = load_chunks()
    print(f"  {len(chunks):,} chunks loaded")

    print("Loading BM25 index …")
    bm25, bm25_ids = load_bm25()
    print(f"  {len(bm25_ids):,} BM25 docs")

    results = []
    for model_info in MODELS:
        result = _evaluate_model(
            model_info,
            chunks,
            bm25,
            bm25_ids,
            tmp_dir,
            openai_api_key,
            skip_openai,
        )
        if result is not None:
            results.append(result)

    # ---------------------------------------------------------------------------
    # Summary table
    # ---------------------------------------------------------------------------
    print(f"\n{'═'*60}")
    print("EXPERIMENT 1 — Embedding Model Comparison (Context Recall)")
    print(f"{'═'*60}")
    print(f"{'Model':<42} {'Macro Recall':>12}")
    print(f"{'─'*42}─{'─'*12}")
    for r in results:
        marker = " ◀ current" if r["model_id"] == "minilm" else ""
        print(f"{r['model_label']:<42} {r['macro_recall']:>12.4f}{marker}")
    print(f"{'─'*60}")

    if len(results) >= 2:
        baseline = next((r for r in results if r["model_id"] == "minilm"), None)
        mpnet = next((r for r in results if r["model_id"] == "mpnet"), None)
        if baseline and mpnet:
            gap = mpnet["macro_recall"] - baseline["macro_recall"]
            pct = gap / baseline["macro_recall"] * 100 if baseline["macro_recall"] > 0 else 0
            print(f"\nmpnet vs MiniLM gap: {gap:+.4f} ({pct:+.1f}%)")
            if abs(pct) <= 10:
                print("✓ Gap ≤ 10% — MiniLM justified for production (20x smaller)")
            else:
                print(f"⚠ Gap > 10% — consider upgrading to mpnet ({pct:+.1f}%)")

    summary = {
        "experiment": "exp1_embeddings",
        "description": "Embedding model comparison — context recall on 10 golden situations",
        "results": results,
    }

    out_path = ROOT / "experiments" / "exp1_results.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nResults written → {out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-openai", action="store_true",
                        help="Skip OpenAI API embedding model")
    args = parser.parse_args()
    main(skip_openai=args.skip_openai)
