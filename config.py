"""
Central configuration — loaded by all modules.
All values come from environment variables with sensible defaults.
Never hardcode paths, model names, or thresholds in module code.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# -------------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent
CORPUS_RAW_DIR       = ROOT_DIR / "corpus" / "raw"
CORPUS_PROCESSED_DIR = ROOT_DIR / "corpus" / "processed"
CORPUS_INDEX_DIR     = ROOT_DIR / "corpus" / "index"
MANIFEST_PATH        = ROOT_DIR / "corpus" / "manifest.json"

CHROMA_PERSIST_DIR   = Path(os.getenv("CHROMA_PERSIST_DIR",
                            str(CORPUS_INDEX_DIR / "chroma_bge_large")))
BM25_INDEX_PATH      = Path(os.getenv("BM25_INDEX_PATH",
                            str(CORPUS_INDEX_DIR / "bm25_index.pkl")))
BM25_CHUNK_IDS_PATH  = CORPUS_INDEX_DIR / "bm25_chunk_ids.json"
CITATION_GRAPH_PATH  = CORPUS_PROCESSED_DIR / "citation_graph.json"
INDEX_META_PATH      = CORPUS_INDEX_DIR / "index_meta.json"

# -------------------------------------------------------------------------
# Models
# -------------------------------------------------------------------------
ANTHROPIC_API_KEY  = os.getenv("ANTHROPIC_API_KEY", "")
SYNTHESIS_MODEL    = os.getenv("SYNTHESIS_MODEL", "claude-sonnet-4-6")
FAST_MODEL         = os.getenv("FAST_MODEL", "claude-haiku-4-5-20251001")
EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
RERANKER_MODEL     = os.getenv("RERANKER_MODEL",
                               "cross-encoder/ms-marco-MiniLM-L-6-v2")

# -------------------------------------------------------------------------
# Retrieval parameters
# -------------------------------------------------------------------------
DENSE_TOP_K              = int(os.getenv("DENSE_TOP_K", "10"))
SPARSE_TOP_K             = int(os.getenv("SPARSE_TOP_K", "10"))
MAX_RERANK_CANDIDATES    = int(os.getenv("MAX_RERANK_CANDIDATES", "40"))
MAX_FINAL_CHUNKS         = int(os.getenv("MAX_FINAL_CHUNKS", "10"))
RRF_K                    = int(os.getenv("RRF_K", "60"))

# -------------------------------------------------------------------------
# Chunking parameters
# -------------------------------------------------------------------------
MAX_CHUNK_TOKENS             = int(os.getenv("MAX_CHUNK_TOKENS", "600"))
SEMANTIC_BREAKPOINT_TYPE     = os.getenv("SEMANTIC_BREAKPOINT_TYPE", "percentile")
SEMANTIC_BREAKPOINT_AMOUNT   = float(os.getenv("SEMANTIC_BREAKPOINT_AMOUNT", "85"))
CONTEXT_WINDOW_NEIGHBOURS    = int(os.getenv("CONTEXT_WINDOW_NEIGHBOURS", "2"))

# -------------------------------------------------------------------------
# Citation graph parameters
# -------------------------------------------------------------------------
CITATION_GRAPH_DEPTH         = int(os.getenv("CITATION_GRAPH_DEPTH", "2"))
MAX_CITATION_ADDITIONS       = int(os.getenv("MAX_CITATION_ADDITIONS", "10"))
CITATION_RESOLUTION_MIN_RATE = float(os.getenv("CITATION_RESOLUTION_MIN_RATE", "0.60"))

# -------------------------------------------------------------------------
# Conversation parameters
# -------------------------------------------------------------------------
MAX_CLARIFICATION_TURNS = int(os.getenv("MAX_CLARIFICATION_TURNS", "3"))

# -------------------------------------------------------------------------
# Evaluation thresholds (minimum to consider POC complete)
# -------------------------------------------------------------------------
MIN_SECTION_HIT_RATE    = 0.75   # was MIN_CONTEXT_PRECISION — see evaluation/metrics.py
MIN_CONTEXT_RECALL      = 0.80
MIN_FAITHFULNESS        = 0.85
MIN_REGIME_CONSISTENCY  = 1.00   # zero tolerance

# -------------------------------------------------------------------------
# ChromaDB
# -------------------------------------------------------------------------
CHROMA_COLLECTION_NAME = "income_tax_chunks"
