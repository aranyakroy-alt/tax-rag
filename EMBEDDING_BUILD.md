# Embedding Index Build Guide

How to build the BGE-large ChromaDB index and monitor it.

---

## Option A — Build Locally (Mac)

### Start the build
```bash
cd "/Users/macbook/Documents/Work/POC/RAG/Tax RAG"
./scripts/build_index.sh
```
- `nohup` — process survives terminal close
- `caffeinate -i` — prevents Mac from sleeping
- Log is written to `logs/embedder_<timestamp>.log`

### Monitor live progress
```bash
tail -f "/Users/macbook/Documents/Work/POC/RAG/Tax RAG/logs/embedder_"*.log
```

### Check if the process is still running
```bash
cat "/Users/macbook/Documents/Work/POC/RAG/Tax RAG/logs/embedder.pid" | xargs ps -p
```

### Confirm it completed successfully
```bash
ls -lh "/Users/macbook/Documents/Work/POC/RAG/Tax RAG/corpus/index/chroma_bge_large/"
```

### Kill the process if needed
```bash
cat "/Users/macbook/Documents/Work/POC/RAG/Tax RAG/logs/embedder.pid" | xargs kill
```

---

## Option B — Build on Google Colab (Recommended — ~5 min on T4 GPU)

**Why:** BGE-large on Mac CPU takes ~26 hrs. Free Colab T4 GPU does it in ~5 min.

### Steps

1. Open [colab.research.google.com](https://colab.research.google.com)
2. Upload `colab_embed.ipynb` from this repo root
3. Set runtime: **Runtime → Change runtime type → T4 GPU → Save**
4. Run all cells in order:

| Cell | Action |
|---|---|
| 1 | Verify GPU is available |
| 2 | Install `sentence-transformers` |
| 3 | Upload the 5 JSONL files from `corpus/processed/` |
| 4 | Load all 5,527 chunks |
| 5 | Embed with `BAAI/bge-large-en-v1.5` on GPU |
| 6 | Save `.npy` checkpoint (~43 MB) |
| 7 | Download both checkpoint files to your Mac |

### After download — move files into place
```bash
mv ~/Downloads/embeddings_checkpoint.npy \
   "/Users/macbook/Documents/Work/POC/RAG/Tax RAG/corpus/index/"

mv ~/Downloads/embeddings_checkpoint_ids.json \
   "/Users/macbook/Documents/Work/POC/RAG/Tax RAG/corpus/index/"
```

### Run local upsert (skips encoding — uses checkpoint)
```bash
cd "/Users/macbook/Documents/Work/POC/RAG/Tax RAG"
source venv/bin/activate
caffeinate -i python3 -m corpus.embedder
```

Expected output:
```
Loading chunks …
  5,527 chunks from .../corpus/processed
  ✓ Checkpoint found — loading embeddings from disk (skipping encode)
  Upserting 5,527 chunks into ChromaDB in batches of 256 …
    5,527/5,527
  Upsert done in ~30s
```

---

## How the Checkpoint Works

The embedder saves a `.npy` file immediately after encoding finishes:

```
corpus/index/
  embeddings_checkpoint.npy        ← 5,527 × 1024 float32 vectors (~43 MB)
  embeddings_checkpoint_ids.json   ← ordered list of chunk_ids
  chroma_bge_large/                ← ChromaDB index (written after upsert)
```

On re-run, if chunk IDs match the checkpoint, **encoding is skipped entirely** — only the ChromaDB upsert runs (~30 sec). This means a failed upsert can always be retried instantly.

---

## Time Comparison

| Method | Encode time | Upsert time | Total |
|---|---|---|---|
| Mac CPU (no checkpoint) | ~26 hrs | ~30 sec | ~26 hrs |
| Mac CPU (checkpoint exists) | 0 sec | ~30 sec | **~30 sec** |
| Colab T4 GPU | ~5 min | — | **~5 min** |

---

## Verifying the Index

After a successful build, confirm the new index is live:

```bash
# Index directory should exist and be ~200MB
ls -lh "/Users/macbook/Documents/Work/POC/RAG/Tax RAG/corpus/index/chroma_bge_large/"

# Restart the API to pick up the new index
cd "/Users/macbook/Documents/Work/POC/RAG/Tax RAG"
source venv/bin/activate
uvicorn api.main:app --reload --port 8000
```

Then run the golden dataset evaluation:
```bash
python3 -m experiments.maxsim_vs_baseline
```
