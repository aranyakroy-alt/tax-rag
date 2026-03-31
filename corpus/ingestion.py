"""
corpus/ingestion.py — Three-level chunking pipeline
=====================================================
Design:
  L1 — Split full document at CHAPTER and top-level Section/rule boundaries.
       Sub-clauses (1), (2), (3) remain attached to their parent section.
  L2 — Split any L1 chunk > 300 tokens at CLAUSE_BOUNDARY (Provided that,
       Explanation, roman numeral sub-items). Keeps legal logic intact.
  L3 — Hard-split any chunk still > 600 tokens at sentence boundaries.
       No SemanticChunker — the legal text within a section is already
       semantically coherent; we just need to honour the token budget.
  Merge — Tiny chunks (< 80 tokens) are absorbed into their successor to
           avoid noise-level retrieval units.

Context headers:
  - ONE structural outline per document via Claude Haiku.
  - Per chunk: 2-sentence header via Haiku (outline + 2 neighbours window).
  - Deterministic fallback when ANTHROPIC_API_KEY is placeholder.

Output:
  corpus/processed/{doc_id}_chunks.jsonl
  Fields: chunk_id, doc_id, section_title, context_header, text,
          token_count, page_start, page_end, chunking_level

CLI:
  python -m corpus.ingestion               # all docs in manifest
  python -m corpus.ingestion --doc IT_ACT_2025
"""

import argparse
import importlib.util as _ilu
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

import pdfplumber

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py directly (bypasses the config/ package dir)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

CORPUS_RAW_DIR            = _cfg.CORPUS_RAW_DIR
CORPUS_PROCESSED_DIR      = _cfg.CORPUS_PROCESSED_DIR
FAST_MODEL                = _cfg.FAST_MODEL
ANTHROPIC_API_KEY         = _cfg.ANTHROPIC_API_KEY
MAX_CHUNK_TOKENS          = _cfg.MAX_CHUNK_TOKENS
CONTEXT_WINDOW_NEIGHBOURS = _cfg.CONTEXT_WINDOW_NEIGHBOURS
MANIFEST_PATH             = _cfg.MANIFEST_PATH
EMBEDDING_MODEL           = _cfg.EMBEDDING_MODEL

# ---------------------------------------------------------------------------
# Regex patterns — spec constants kept verbatim
# ---------------------------------------------------------------------------
# Used for section-header DETECTION and as a spec export
SECTION_HEADER = re.compile(
    r'^(CHAPTER\s+[IVXLC]+|Section\s+\d+[A-Z]{0,3}|'
    r'\d+[A-Z]{0,3}\.\s+[A-Z]|\(\d+[a-z]?\)\s+[A-Z])',
    re.MULTILINE,
)

# Used for L2 clause-boundary splits
CLAUSE_BOUNDARY = re.compile(
    r'\n\s*(?=Provided that|Explanation\s*[\d\-\u2014]|'
    r'where\s+[a-z]+\s+means|\([ivxlc]+\)\s+[A-Z])'
)

# L1 SPLIT — coarser: only true top-level section boundaries
# Keeps sub-clauses (1), (2), (3) attached to their parent section
_L1_SPLIT = re.compile(
    r'^(?:'
    r'CHAPTER\s+[IVXLC]+'          # CHAPTER IV
    r'|Section\s+\d+[A-Z]{0,3}'    # Section 80C, Section 44ADA
    r'|\d+[A-Z]{0,3}\.\s+[A-Z]'    # 80C. Deduction …  /  44ADA. Presumptive …
    r')',
    re.MULTILINE,
)

_SENTENCE_END = re.compile(r'(?<=[.!?])\s+')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _tok(text: str) -> int:
    """Approximate token count: words * 1.3."""
    return max(1, int(len(text.split()) * 1.3))


# Signals that the front-matter/TOC has ended and body text begins.
# Must be patterns that ONLY appear in the body, not in the TOC index.
_BODY_START_SIGNALS = re.compile(
    r'BE\s+it\s+enacted|'                   # Acts start here
    r'An\s+Act\s+to\s+(?:consolidate|amend|provide)|'  # Act preamble
    r'MINISTRY\s+OF\s+FINANCE\s*\n.*?(?:Income[\s\-]Tax\s+Rules)',  # Rules preamble
    re.IGNORECASE | re.DOTALL,
)

# Gazette header noise lines (repeated PDF artefacts in IT_RULES_1962)
_GAZETTE_NOISE = re.compile(
    r'^\s*(?:\d+\s+)?(?:THE\s+GAZETTE\s+OF\s+INDIA|भारत\s*का\s*राजपत्र|'
    r'EXTRAORDINARY\s*\[PART\s+II|MINISTRY\s+OF\s+FINANCE\s*$|'
    r'\[PART\s+II[—\-]SEC)',
    re.MULTILINE | re.IGNORECASE,
)

# Footnote-only lines (editorial annotations in indiacode consolidations)
# e.g. "1. Subs. by Act 10 of 1965, s. 4 ..."  /  "2. Ins. by Act ..."
_FOOTNOTE_LINE = re.compile(
    r'^\s*\d+[\*†]?\.\s+(?:Subs\.|Ins\.|Omitted|Sub\.|Now\s+see|See\s+|'
    r'Added\s+|Deleted\s+|Substituted\s+|The\s+words)',
    re.MULTILINE,
)


def _clean_text(doc_id: str, text: str) -> str:
    """
    Per-document text cleanup before chunking:
    - IT_ACT_1961 / indiacode PDFs: strip footnote-only lines and
      everything before the body starts (Arrangement of Sections index).
    - IT_RULES_1962 / gazette PDFs: strip repeated gazette header lines.
    """
    # Strip repeated gazette header artefacts
    text = _GAZETTE_NOISE.sub("", text)

    # Strip footnote annotation lines
    text = _FOOTNOTE_LINE.sub("", text)

    # For Act/Rules documents: skip the front-matter TOC.
    # Body start signals only appear in the actual body, never in the TOC index.
    # Require the match to be at least 5KB in to avoid false positives in preambles.
    m = _BODY_START_SIGNALS.search(text)
    if m and m.start() > 5000:
        # Rewind to nearest newline before the match to keep the preamble line
        rewind = text.rfind("\n", 0, m.start())
        text = text[rewind + 1 if rewind >= 0 else m.start():]

    # Strip indiacode.nic.in footnote insertion markers like "4[", "1[", "12["
    # that prefix section text: "4[80C. Deduction…" → "80C. Deduction…"
    text = re.sub(r'(?m)^\d+\[', '', text)
    # Also strip closing footnote markers like "]" at end of line
    text = re.sub(r'\]\s*$', '', text, flags=re.MULTILINE)

    return text


def _extract(pdf_path: Path) -> tuple:
    """Return (full_text, page_char_offsets)."""
    pages: list = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    full = "\n".join(pages)
    offsets: list = []
    pos = 0
    for p in pages:
        offsets.append(pos)
        pos += len(p) + 1
    return full, offsets


def _page(char_offset: int, offsets: list) -> int:
    pg = 1
    for i, o in enumerate(offsets):
        if char_offset >= o:
            pg = i + 1
        else:
            break
    return pg


# ---------------------------------------------------------------------------
# Level 1 — top-level section splits
# ---------------------------------------------------------------------------
def _split_l1(text: str) -> list:
    spans = []
    for m in _L1_SPLIT.finditer(text):
        spans.append((m.start(), m.end(), m.group(0).strip()))

    result = []
    if spans and spans[0][0] > 0:
        pre = text[: spans[0][0]].strip()
        if pre:
            result.append(("Preamble", pre, 0))
    if not spans:
        return [("Document", text.strip(), 0)]

    for i, (start, end, title) in enumerate(spans):
        chunk_end = spans[i + 1][0] if i + 1 < len(spans) else len(text)
        chunk_text = text[start:chunk_end].strip()
        if chunk_text:
            result.append((title, chunk_text, start))
    return result


# ---------------------------------------------------------------------------
# Level 2 — clause-boundary splits for chunks > 300 tokens
# ---------------------------------------------------------------------------
def _split_l2(title: str, text: str, start: int) -> list:
    if _tok(text) <= 300:
        return [(title, text, start)]
    parts = CLAUSE_BOUNDARY.split(text)
    result = []
    pos = start
    for part in parts:
        s = part.strip()
        if s:
            result.append((title, s, pos))
        pos += len(part)
    return result or [(title, text, start)]


# ---------------------------------------------------------------------------
# Level 3 — sentence-boundary hard split for chunks still > 600 tokens
# ---------------------------------------------------------------------------
def _split_l3(title: str, text: str, start: int) -> list:
    if _tok(text) <= MAX_CHUNK_TOKENS:
        return [(title, text, start)]

    sentences = _SENTENCE_END.split(text)
    result = []
    bucket = []
    bucket_tok = 0

    for sent in sentences:
        st = _tok(sent)
        if bucket and bucket_tok + st > MAX_CHUNK_TOKENS:
            piece = " ".join(bucket).strip()
            if piece:
                result.append((title, piece, start))
            bucket = [sent]
            bucket_tok = st
        else:
            bucket.append(sent)
            bucket_tok += st

    if bucket:
        piece = " ".join(bucket).strip()
        if piece:
            result.append((title, piece, start))

    # Final word-split safety
    final = []
    for t2, tx, off in result:
        if _tok(tx) > MAX_CHUNK_TOKENS:
            words = tx.split()
            step = int(MAX_CHUNK_TOKENS / 1.3)
            for j in range(0, len(words), step):
                piece = " ".join(words[j : j + step]).strip()
                if piece:
                    final.append((t2, piece, off))
        else:
            final.append((t2, tx, off))
    return final or [(title, text, start)]


# ---------------------------------------------------------------------------
# Merge tiny chunks (< 80 tokens) into successor
# ---------------------------------------------------------------------------
_MERGE_MIN = 80


def _merge_tiny(chunks: list) -> list:
    if not chunks:
        return chunks
    merged = []
    pending = None
    for item in chunks:
        title, text, offset, level = item
        if pending is None:
            pending = item
        else:
            pt, px, po, pl = pending
            if _tok(px) < _MERGE_MIN:
                combined = px + "\n" + text
                pending = (pt, combined, po, min(pl, level))
            else:
                merged.append(pending)
                pending = item
    if pending is not None:
        pt, px, po, pl = pending
        if _tok(px) < _MERGE_MIN and merged:
            lt, lx, lo, ll = merged[-1]
            merged[-1] = (lt, lx + "\n" + px, lo, ll)
        else:
            merged.append(pending)
    return merged


# ---------------------------------------------------------------------------
# Claude Haiku helpers
# ---------------------------------------------------------------------------
_API_OK: Optional[bool] = None


def _api_available() -> bool:
    global _API_OK
    if _API_OK is None:
        key = ANTHROPIC_API_KEY or ""
        _API_OK = bool(key and key not in ("your_key_here", "") and len(key) > 20)
    return _API_OK


def _haiku(prompt: str, max_tokens: int = 256, retries: int = 3) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    for attempt in range(retries):
        try:
            msg = client.messages.create(
                model=FAST_MODEL,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text.strip()
        except anthropic.RateLimitError:
            time.sleep(2 ** attempt)
        except Exception as e:
            print(f"  [haiku] attempt {attempt+1}: {e}", file=sys.stderr)
            time.sleep(1)
    return ""


def _outline(doc_id: str, full_text: str) -> str:
    if not _api_available():
        headers = _L1_SPLIT.findall(full_text)
        seen: set = set()
        uniq = []
        for h in headers:
            k = h.strip()[:60]
            if k not in seen:
                seen.add(k)
                uniq.append(k)
            if len(uniq) >= 80:
                break
        return f"Document: {doc_id}\n" + "\n".join(uniq)

    sample = " ".join(full_text.split()[:8000])
    prompt = (
        f"Document ID: {doc_id}\n\nText (first ~8000 words):\n{sample}\n\n"
        "Write a structural outline listing each chapter name and its section range "
        "(e.g. 'Chapter IV — Computation of Income, Sections 14-59'). "
        "~200 words, no preamble."
    )
    return _haiku(prompt, max_tokens=400) or f"Document: {doc_id}\n(outline unavailable)"


def _context_header(outline: str, before: list, target: str, after: list,
                    section_title: str) -> str:
    if not _api_available():
        return (
            f"This chunk is from '{section_title}'. "
            f"It covers {len(target.split())} words of regulatory text."
        )
    prompt = (
        f"Document outline:\n{outline}\n\n"
        f"Preceding chunks:\n{'---'.join(before[-2:]) or '(none)'}\n\n"
        f"Target (section: {section_title}):\n{target}\n\n"
        f"Following chunks:\n{'---'.join(after[:2]) or '(none)'}\n\n"
        "Write exactly 2 sentences: (1) where this chunk sits by chapter/section, "
        "(2) what regulatory concept it covers. Include section numbers. No preamble."
    )
    result = _haiku(prompt, max_tokens=120)
    return result or (
        f"This chunk is from '{section_title}'. "
        f"It covers {len(target.split())} words of regulatory text."
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def _chunk_id(doc_id: str, idx: int) -> str:
    return f"{doc_id}_{idx:04d}"


def process_document(doc_id: str, pdf_path: Path) -> list:
    print(f"\n[{doc_id}] Reading PDF …")
    full_text, page_offsets = _extract(pdf_path)
    print(f"[{doc_id}] {len(page_offsets)} pages, {len(full_text):,} chars")

    # Clean: strip TOC/front-matter, footnotes, gazette header artefacts
    full_text = _clean_text(doc_id, full_text)
    print(f"[{doc_id}] After cleanup: {len(full_text):,} chars")

    l1 = _split_l1(full_text)
    print(f"[{doc_id}] L1: {len(l1)} section chunks")

    l2 = []
    for title, text, off in l1:
        l2.extend(_split_l2(title, text, off))
    print(f"[{doc_id}] L2: {len(l2)} chunks after clause splits")

    l3 = []
    for title, text, off in l2:
        if _tok(text) > MAX_CHUNK_TOKENS:
            for t2, tx, off2 in _split_l3(title, text, off):
                l3.append((t2, tx, off2, 3))
        else:
            l3.append((title, text, off, 2))
    print(f"[{doc_id}] L3: {len(l3)} chunks after hard splits")

    l3 = _merge_tiny(l3)
    print(f"[{doc_id}] After merge: {len(l3)} chunks")
    if l3:
        toks = [_tok(tx) for _, tx, _, _ in l3]
        print(f"[{doc_id}] Tokens: min={min(toks)} max={max(toks)} avg={sum(toks)//len(toks)}")

    print(f"[{doc_id}] Generating outline …")
    outline = _outline(doc_id, full_text)

    print(f"[{doc_id}] Generating context headers …")
    texts = [tx for _, tx, _, _ in l3]

    results = []
    for i, (section_title, text, char_off, level) in enumerate(l3):
        before = texts[max(0, i - CONTEXT_WINDOW_NEIGHBOURS) : i]
        after  = texts[i + 1 : i + 1 + CONTEXT_WINDOW_NEIGHBOURS]
        header = _context_header(outline, before, text, after, section_title)
        results.append({
            "chunk_id":       _chunk_id(doc_id, i),
            "doc_id":         doc_id,
            "section_title":  section_title,
            "context_header": header,
            "text":           text,
            "token_count":    _tok(text),
            "page_start":     _page(char_off, page_offsets),
            "page_end":       _page(char_off + len(text), page_offsets),
            "chunking_level": level,
        })

    # Hard-cap safety net
    final = []
    oc = 0
    for c in results:
        if c["token_count"] > MAX_CHUNK_TOKENS:
            words = c["text"].split()
            step = int(MAX_CHUNK_TOKENS / 1.3)
            for j in range(0, len(words), step):
                piece = " ".join(words[j : j + step]).strip()
                if piece:
                    nc = dict(c)
                    nc["chunk_id"]    = _chunk_id(doc_id, 50000 + oc)
                    nc["text"]        = piece
                    nc["token_count"] = _tok(piece)
                    nc["chunking_level"] = 3
                    final.append(nc)
                    oc += 1
        else:
            final.append(c)

    over = sum(1 for c in final if c["token_count"] > MAX_CHUNK_TOKENS)
    print(f"[{doc_id}] Final: {len(final)} chunks | over-600: {over} | "
          f"max={max(c['token_count'] for c in final)}")
    return final


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def write_chunks(doc_id: str, chunks: list) -> Path:
    CORPUS_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = CORPUS_PROCESSED_DIR / f"{doc_id}_chunks.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"[{doc_id}] Written → {out}")
    return out


def _manifest_docs() -> list:
    if not MANIFEST_PATH.exists():
        return [(p.stem, p) for p in sorted(CORPUS_RAW_DIR.glob("*.pdf"))]
    manifest = json.loads(MANIFEST_PATH.read_text())
    docs = []
    for doc_id, entry in manifest.get("documents", {}).items():
        if entry.get("status") in ("ok", "skipped"):
            pdf = CORPUS_RAW_DIR / f"{doc_id}.pdf"
            if pdf.exists():
                docs.append((doc_id, pdf))
    return docs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Chunk PDF corpus for RAG ingestion")
    ap.add_argument("--doc", metavar="DOC_ID", default=None,
                    help="Single document ID (e.g. IT_ACT_2025). "
                         "Omit to process all manifest docs.")
    args = ap.parse_args()

    if args.doc:
        pdf = CORPUS_RAW_DIR / f"{args.doc}.pdf"
        if not pdf.exists():
            print(f"ERROR: {pdf} not found", file=sys.stderr)
            sys.exit(1)
        docs = [(args.doc, pdf)]
    else:
        docs = _manifest_docs()
        if not docs:
            print("No downloaded documents in manifest.", file=sys.stderr)
            sys.exit(1)

    print(f"Processing {len(docs)} document(s) …")
    for doc_id, pdf_path in docs:
        chunks = process_document(doc_id, pdf_path)
        write_chunks(doc_id, chunks)

    print(f"\nIngestion complete → {CORPUS_PROCESSED_DIR}")


if __name__ == "__main__":
    main()
