"""
corpus/embedder.py — Dense + sparse index builder
==================================================
Reads every chunk from corpus/processed/*_chunks.jsonl, then:

  1. Dense index (ChromaDB / all-MiniLM-L6-v2)
     Embedding text = context_header + "\\n\\n" + text
     Stored metadata: chunk_id, doc_id, section_title, doc_type,
                      page_start, page_end, chunking_level, token_count
     Collection: "income_tax_chunks" (cosine space)
     Upserted in batches of BATCH_SIZE to stay within ChromaDB limits.

  2. Sparse index (BM25Okapi)
     Tokenised on chunk text only (lowercase split).
     Persisted via index_store.save_bm25().

  3. Chunk store
     Full {chunk_id: chunk_dict} map written via index_store.save_chunks()
     for fast lookup by chunk_id at query time.

  4. corpus/index/index_meta.json
     Summary: total_chunks, docs_indexed, embedding_model, bm25_tokenisation.

CLI:
  python -m corpus.embedder

Idempotent — re-running upserts into ChromaDB (existing IDs are updated,
not duplicated).  Delete corpus/index/chroma to force a full rebuild.
"""

import importlib.util as _ilu
import json
import time
from pathlib import Path

from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py (bypasses config/ package directory)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

CORPUS_PROCESSED_DIR: Path = _cfg.CORPUS_PROCESSED_DIR
CORPUS_INDEX_DIR: Path     = _cfg.CORPUS_INDEX_DIR
CHROMA_PERSIST_DIR: Path   = _cfg.CHROMA_PERSIST_DIR
EMBEDDING_MODEL: str       = _cfg.EMBEDDING_MODEL
INDEX_META_PATH: Path      = _cfg.INDEX_META_PATH

from corpus.index_store import save_chunks, save_bm25, get_chroma_collection

BATCH_SIZE = 256  # ChromaDB upsert batch size

# Map doc_id prefixes → doc_type (used as metadata for future filtering)
_DOC_TYPE_MAP = {
    "IT_ACT_1961":      "act",
    "IT_ACT_2025":      "act",
    "IT_ACT_2024_NO2":  "finance_act",
    "IT_RULES_1962":    "rules",
    "CBDT_CIRCULAR":    "circular",
}


def _doc_type(doc_id: str) -> str:
    for prefix, dtype in _DOC_TYPE_MAP.items():
        if doc_id.startswith(prefix):
            return dtype
    return "other"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_chunks() -> dict:
    """Return {chunk_id: chunk_dict} from all *_chunks.jsonl files."""
    chunks: dict = {}
    for path in sorted(CORPUS_PROCESSED_DIR.glob("*_chunks.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            chunks[obj["chunk_id"]] = obj
    return chunks


# ---------------------------------------------------------------------------
# Dense indexing
# ---------------------------------------------------------------------------

# Checkpoint paths — saved next to the index so encode is never repeated
_EMBED_CHECKPOINT_NPY  = CORPUS_INDEX_DIR / "embeddings_checkpoint.npy"
_EMBED_CHECKPOINT_IDS  = CORPUS_INDEX_DIR / "embeddings_checkpoint_ids.json"


def _encode_with_checkpoint(chunk_list: list, documents: list, ids: list) -> list:
    """
    Encode documents with SentenceTransformer and save as .npy checkpoint.
    If a valid checkpoint already exists for the same chunk IDs, load it instead.
    Returns list-of-lists (float32 vectors).
    """
    import numpy as np
    from sentence_transformers import SentenceTransformer

    # --- Check for existing checkpoint ---
    if _EMBED_CHECKPOINT_NPY.exists() and _EMBED_CHECKPOINT_IDS.exists():
        saved_ids = json.loads(_EMBED_CHECKPOINT_IDS.read_text())
        if saved_ids == ids:
            print(f"  ✓ Checkpoint found — loading embeddings from disk (skipping encode)")
            return np.load(str(_EMBED_CHECKPOINT_NPY)).tolist()
        else:
            print(f"  ! Checkpoint exists but chunk IDs differ — re-encoding")

    # --- Encode ---
    # Use MPS (Apple Silicon GPU) when available, else CPU
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"  Encoding {len(documents):,} chunks with {EMBEDDING_MODEL} on {device} …")
    t0 = time.time()
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    emb_array = model.encode(
        documents,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    print(f"  Encoding done in {time.time() - t0:.1f}s — saving checkpoint …")

    # --- Save checkpoint ---
    CORPUS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(_EMBED_CHECKPOINT_NPY), emb_array)
    _EMBED_CHECKPOINT_IDS.write_text(json.dumps(ids))
    print(f"  Checkpoint saved → {_EMBED_CHECKPOINT_NPY.name}  ({emb_array.nbytes / 1e6:.1f} MB)")

    return emb_array.tolist()


def build_dense_index(chunks: dict) -> int:
    """
    1. Encode all chunks (or load from checkpoint if already done).
    2. Upsert into ChromaDB with pre-computed vectors.
    Returns total count of documents in collection after upsert.
    """
    import chromadb

    chunk_list = list(chunks.values())
    total = len(chunk_list)

    documents = [
        c.get("context_header", "") + "\n\n" + c["text"]
        for c in chunk_list
    ]
    ids = [c["chunk_id"] for c in chunk_list]
    metadatas = [
        {
            "chunk_id":       c["chunk_id"],
            "doc_id":         c["doc_id"],
            "doc_type":       _doc_type(c["doc_id"]),
            "section_title":  c.get("section_title", ""),
            "page_start":     c.get("page_start", 0),
            "page_end":       c.get("page_end", 0),
            "chunking_level": c.get("chunking_level", 1),
            "token_count":    c.get("token_count", 0),
        }
        for c in chunk_list
    ]

    # Step 1: Encode (or restore from checkpoint)
    embeddings = _encode_with_checkpoint(chunk_list, documents, ids)

    # Step 2: Create ChromaDB collection (no embedding function — vectors supplied)
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
    collection = client.get_or_create_collection(
        name="income_tax_chunks",
        metadata={"hnsw:space": "cosine"},
    )

    # Step 3: Upsert in batches
    print(f"  Upserting {total:,} chunks into ChromaDB in batches of {BATCH_SIZE} …")
    t1 = time.time()
    for i in range(0, total, BATCH_SIZE):
        collection.upsert(
            embeddings=embeddings[i : i + BATCH_SIZE],
            documents=documents[i : i + BATCH_SIZE],
            ids=ids[i : i + BATCH_SIZE],
            metadatas=metadatas[i : i + BATCH_SIZE],
        )
        done = min(i + BATCH_SIZE, total)
        print(f"    {done:,}/{total:,}", end="\r")

    print()
    print(f"  Upsert done in {time.time() - t1:.1f}s")
    return collection.count()


# ---------------------------------------------------------------------------
# Sparse indexing
# ---------------------------------------------------------------------------

def build_bm25_index(chunks: dict):
    """
    Build BM25Okapi index on chunk text (lowercase split).
    Returns (bm25, chunk_ids).
    """
    print("  Building BM25 index on chunk text …")
    chunk_ids = list(chunks.keys())
    corpus_tok = [chunks[cid]["text"].lower().split() for cid in chunk_ids]
    bm25 = BM25Okapi(corpus_tok)
    return bm25, chunk_ids


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading chunks …")
    chunks = load_all_chunks()
    print(f"  {len(chunks):,} chunks from {CORPUS_PROCESSED_DIR}")

    # --- Dense ---
    chroma_count = build_dense_index(chunks)

    # --- Sparse ---
    bm25, chunk_ids = build_bm25_index(chunks)
    save_bm25(bm25, chunk_ids)
    print(f"  BM25 index saved ({len(chunk_ids):,} docs)")

    # --- Chunk store ---
    save_chunks(chunks)
    print(f"  Chunk store saved ({len(chunks):,} entries)")

    # --- Index meta ---
    doc_ids = sorted({c["doc_id"] for c in chunks.values()})
    meta = {
        "total_chunks":     chroma_count,
        "docs_indexed":     doc_ids,
        "embedding_model":  EMBEDDING_MODEL,
        "bm25_tokenisation": "text.lower().split()",
        "chroma_collection": "income_tax_chunks",
        "chroma_space":      "cosine",
    }
    INDEX_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_META_PATH.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  index_meta.json written → {INDEX_META_PATH}")
    print(f"\nDone. {chroma_count:,} chunks indexed.")


if __name__ == "__main__":
    main()
