import sys
sys.path.insert(0, '.')
from corpus.index_store import load_chunks
from retrieval.anchor_retriever import anchor_chunk_lookup

chunks = load_chunks()
print(f"Loaded {len(chunks)} chunks\n")

for hint in ['80CCD1B','80CCD2','80C','16ia','87A','115BAC','44ADA','139','24b','6(1A)','80TTB','194A','112A']:
    results = anchor_chunk_lookup(hint, chunks, top_k=3)
    found_titles = [r['section_title'] for r in results]
    print(("OK  " if results else "MISS"), hint, '->', len(results), found_titles)
