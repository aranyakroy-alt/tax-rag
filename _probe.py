import pdfplumber, re, json
from pathlib import Path

# --- 1. Find 80C in IT_ACT_2025 PDF ---
with pdfplumber.open('corpus/raw/IT_ACT_2025.pdf') as pdf:
    for pg in pdf.pages:
        t = pg.extract_text() or ''
        if re.search(r'\b80C\b', t):
            idx = t.find('80C')
            print(f"=== PDF page {pg.page_number}: raw text around 80C ===")
            print(t[max(0,idx-300):idx+600])
            break

# --- 2. What do the current chunks look like for 80C? ---
print("\n\n=== Current JSONL chunks around 80C ===")
chunks = [json.loads(l) for l in Path('corpus/processed/IT_ACT_2025_chunks.jsonl').read_text().strip().split('\n')]
for i,c in enumerate(chunks):
    if re.search(r'\b80C\b', c['text'][:80]) or re.search(r'\b80C\b', c.get('section_title','')):
        for j in range(max(0,i-1), min(len(chunks), i+8)):
            cc = chunks[j]
            print(f"[{j}] title={repr(cc['section_title'][:50])} | tokens={cc['token_count']} | level={cc['chunking_level']}")
            print(f"     {cc['text'][:200]}\n")
        break

# --- 3. Sample of consecutive chunks in IT_ACT_1961 (high fragment count) ---
print("=== IT_ACT_1961: consecutive chunks 200-210 ===")
c1961 = [json.loads(l) for l in Path('corpus/processed/IT_ACT_1961_chunks.jsonl').read_text().strip().split('\n')]
for c in c1961[200:210]:
    print(f"  title={repr(c['section_title'][:40])} tokens={c['token_count']}")
    print(f"  text: {c['text'][:120]}\n")
