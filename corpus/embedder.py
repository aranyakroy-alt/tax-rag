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

def build_dense_index(chunks: dict) -> int:
    """
    Upsert all chunks into ChromaDB.
    Returns total count of documents in collection after upsert.
    """
    collection = get_chroma_collection()
    chunk_list = list(chunks.values())
    total = len(chunk_list)

    print(f"  Upserting {total:,} chunks into ChromaDB in batches of {BATCH_SIZE} …")
    t0 = time.time()

    for i in range(0, total, BATCH_SIZE):
        batch = chunk_list[i : i + BATCH_SIZE]
        documents = [
            c.get("context_header", "") + "\n\n" + c["text"]
            for c in batch
        ]
        ids = [c["chunk_id"] for c in batch]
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
            for c in batch
        ]
        collection.upsert(documents=documents, ids=ids, metadatas=metadatas)

        done = min(i + BATCH_SIZE, total)
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        print(f"    {done:,}/{total:,}  ({rate:.0f} chunks/s)", end="\r")

    print()  # newline after \r
    elapsed_total = time.time() - t0
    print(f"  Dense index built in {elapsed_total:.1f}s")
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
