"""
corpus/index_store.py — Persistence helpers for the retrieval index
====================================================================
Provides a stable API for saving/loading the BM25 index, the chunk
store, and the ChromaDB collection.  All paths come from config.py.

Functions
---------
save_chunks(chunks)     Persist {chunk_id: chunk_dict} to JSON.
load_chunks()           Load and return the chunk store dict.
save_bm25(bm25, ids)    Pickle the BM25Okapi object + save chunk_id list.
load_bm25()             Load and return (BM25Okapi, chunk_id_list).
get_chroma_collection() Return (creating if needed) the persistent
                        ChromaDB collection "income_tax_chunks".
"""

import importlib.util as _ilu
import json
import pickle
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py (bypasses config/ package directory)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

CORPUS_INDEX_DIR: Path   = _cfg.CORPUS_INDEX_DIR
BM25_INDEX_PATH: Path    = _cfg.BM25_INDEX_PATH
BM25_CHUNK_IDS_PATH: Path = _cfg.BM25_CHUNK_IDS_PATH
CHROMA_PERSIST_DIR: Path = _cfg.CHROMA_PERSIST_DIR
EMBEDDING_MODEL: str     = _cfg.EMBEDDING_MODEL

_CHUNKS_STORE_PATH = CORPUS_INDEX_DIR / "chunks_store.json"

COLLECTION_NAME = "income_tax_chunks"


# ---------------------------------------------------------------------------
# Chunk store
# ---------------------------------------------------------------------------

def save_chunks(chunks: dict) -> None:
    """Persist {chunk_id: chunk_dict} mapping to corpus/index/chunks_store.json."""
    _CHUNKS_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CHUNKS_STORE_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )


def load_chunks() -> dict:
    """Load and return the {chunk_id: chunk_dict} mapping."""
    if not _CHUNKS_STORE_PATH.exists():
        raise FileNotFoundError(
            f"Chunk store not found at {_CHUNKS_STORE_PATH}. "
            "Run `python -m corpus.embedder` first."
        )
    return json.loads(_CHUNKS_STORE_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# BM25 index
# ---------------------------------------------------------------------------

def save_bm25(bm25, chunk_ids: list) -> None:
    """
    Pickle the BM25Okapi object to BM25_INDEX_PATH and write the ordered
    chunk_id list to BM25_CHUNK_IDS_PATH as JSON.
    """
    BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_INDEX_PATH, "wb") as fh:
        pickle.dump(bm25, fh, protocol=pickle.HIGHEST_PROTOCOL)
    BM25_CHUNK_IDS_PATH.write_text(
        json.dumps(chunk_ids, ensure_ascii=False), encoding="utf-8"
    )


def load_bm25():
    """
    Load and return (BM25Okapi, chunk_id_list).
    Raises FileNotFoundError if the index has not been built yet.
    """
    if not BM25_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"BM25 index not found at {BM25_INDEX_PATH}. "
            "Run `python -m corpus.embedder` first."
        )
    with open(BM25_INDEX_PATH, "rb") as fh:
        bm25 = pickle.load(fh)
    chunk_ids = json.loads(BM25_CHUNK_IDS_PATH.read_text(encoding="utf-8"))
    return bm25, chunk_ids


# ---------------------------------------------------------------------------
# ChromaDB collection
# ---------------------------------------------------------------------------

def get_chroma_collection():
    """
    Return the persistent ChromaDB collection "income_tax_chunks",
    creating it (with the all-MiniLM-L6-v2 embedding function) if it
    does not already exist.
    """
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return collection
