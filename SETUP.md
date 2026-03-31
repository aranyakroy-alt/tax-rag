# Income Tax RAG — Corpus Setup

## Automated fetch (recommended)

```bash
# Fetch base act + amendments (covers 9/10 golden dataset situations)
python -m corpus.fetcher --priority 2

# Fetch everything including CBDT circulars
python -m corpus.fetcher --priority 3
```

## If government site blocks automated fetch

The Income Tax India website occasionally blocks programmatic access.
Manual download fallback:

| Document | URL | Save as |
|---|---|---|
| IT Act 2025 | https://incometaxindia.gov.in/Documents/income-tax-act-1961-as-amended-by-finance-act-2025.pdf | corpus/raw/IT_ACT_2025.pdf |
| IT Act 2024 | https://incometaxindia.gov.in/documents/income-tax-act-1961-amended-by-finance-act-2024.pdf | corpus/raw/IT_ACT_2024.pdf |
| CBDT Circular 3/2025 | https://incometaxindia.gov.in/communications/circular/circular-no-03-2025.pdf | corpus/raw/CBDT_CIRCULAR_03_2025.pdf |

After manual download, run:
```bash
# Validate manually downloaded files
python -m corpus.fetcher --priority 2
# Fetcher skips existing valid files, validates them, and updates manifest
```

## After fetching

```bash
python -m corpus.ingestion          # chunk all PDFs
python -m corpus.citation_extractor # build citation graph
python -m corpus.embedder           # create vector index + BM25
```

## Adding a new Finance Act

1. Open `config/source_registry.py`
2. Add one entry to `SOURCE_REGISTRY`
3. Run `python -m corpus.fetcher --priority 1`
4. Run `python -m corpus.ingestion` (incremental — only processes new files)
5. Run `python -m corpus.embedder` (incremental — only indexes new chunks)

Nothing else changes.
