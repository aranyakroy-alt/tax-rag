"""
Corpus Fetcher — Income Tax RAG
=================================
Downloads all documents defined in source_registry.py.

Design decisions:
  - Curated URL registry, not dynamic scraping. Government sites
    restructure frequently. A maintained registry is more reliable
    than a fragile scraper.
  - Validates every download: checks PDF header, minimum size,
    not a redirect/login page.
  - Writes a manifest after each run so the pipeline knows
    exactly what corpus version it is operating on.
  - Idempotent: re-running skips already-downloaded files
    unless force_refresh=True.

Usage:
  python -m corpus.fetcher                    # fetch P1 only
  python -m corpus.fetcher --priority 2       # fetch P1 + P2
  python -m corpus.fetcher --priority 3       # fetch all
  python -m corpus.fetcher --force            # re-download all
"""

import os
import json
import hashlib
import argparse
import time
from datetime import datetime
from pathlib import Path

import requests

# Registry import — works when run from project root
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.source_registry import SOURCE_REGISTRY, get_by_priority

# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------

RAW_DIR = Path(__file__).parent / "raw"
MANIFEST_PATH = Path(__file__).parent / "manifest.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; IncometaxRAG-Research/1.0; "
        "educational use only)"
    )
}

MIN_PDF_SIZE_BYTES = 50_000       # anything smaller is likely a redirect page
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2
REQUEST_TIMEOUT = 60


# -------------------------------------------------------------------------
# Core fetcher
# -------------------------------------------------------------------------

def fetch_document(source: dict, force: bool = False) -> dict:
    """
    Download a single document from source registry entry.
    Returns a result dict with status, path, hash, size.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{source['id']}.pdf"
    output_path = RAW_DIR / filename

    # Skip if already downloaded and not forcing refresh
    if output_path.exists() and not force:
        file_size = output_path.stat().st_size
        if file_size >= MIN_PDF_SIZE_BYTES:
            print(f"  [SKIP] {source['id']} — already downloaded ({file_size:,} bytes)")
            return _build_result(source, "skipped", output_path)

    print(f"  [FETCH] {source['id']} — {source['label']}")
    print(f"          URL: {source['url']}")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                source["url"],
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT,
                stream=True,
            )

            if response.status_code != 200:
                print(f"          HTTP {response.status_code} on attempt {attempt}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS)
                continue

            # Stream to file
            content = b""
            for chunk in response.iter_content(chunk_size=8192):
                content += chunk

            # Validate before writing
            validation = _validate_pdf(content, source["id"])
            if not validation["valid"]:
                print(f"          [INVALID] {validation['reason']}")
                return _build_result(source, "invalid", None,
                                     error=validation["reason"])

            # Write to disk
            output_path.write_bytes(content)
            print(f"          [OK] {len(content):,} bytes → {output_path.name}")
            return _build_result(source, "success", output_path, content=content)

        except requests.exceptions.Timeout:
            print(f"          Timeout on attempt {attempt}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

        except requests.exceptions.RequestException as e:
            print(f"          Request error: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

    return _build_result(source, "failed", None,
                         error=f"Failed after {MAX_RETRIES} attempts")


def _validate_pdf(content: bytes, doc_id: str) -> dict:
    """
    Validate downloaded content is a real PDF, not a redirect page.
    Checks:
      1. Not an HTML login/error page  (checked first — most informative)
      2. Starts with PDF magic bytes %PDF
      3. Minimum size threshold
    """
    # Check for HTML before size — gives the most actionable error message
    if b"<html" in content[:500].lower() or b"<!doctype" in content[:500].lower():
        return {
            "valid": False,
            "reason": "Received HTML page — URL may have changed or requires login"
        }

    # PDF magic bytes
    if not content[:4] == b"%PDF":
        return {
            "valid": False,
            "reason": "Not a valid PDF — missing %PDF header"
        }

    if len(content) < MIN_PDF_SIZE_BYTES:
        return {
            "valid": False,
            "reason": f"Too small ({len(content)} bytes) — likely redirect page"
        }

    return {"valid": True, "reason": "OK"}


def _build_result(
    source: dict,
    status: str,
    path,
    content: bytes = None,
    error: str = None
) -> dict:
    """Build standardised result dict for manifest."""
    result = {
        "id": source["id"],
        "label": source["label"],
        "url": source["url"],
        "priority": source["priority"],
        "doc_type": source["doc_type"],
        "status": status,
        "timestamp": datetime.utcnow().isoformat(),
        "path": str(path) if path else None,
        "size_bytes": path.stat().st_size if path and path.exists() else None,
        "sha256": None,
        "error": error,
    }

    # Compute hash for integrity checking
    if content:
        result["sha256"] = hashlib.sha256(content).hexdigest()
    elif path and path.exists():
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    return result


# -------------------------------------------------------------------------
# Manifest management
# -------------------------------------------------------------------------

def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {"version": 1, "last_run": None, "documents": {}}


def save_manifest(manifest: dict):
    manifest["last_run"] = datetime.utcnow().isoformat()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"\n  Manifest saved → {MANIFEST_PATH}")


def print_manifest_summary(manifest: dict):
    docs = manifest.get("documents", {})
    success = [d for d in docs.values() if d["status"] in ("success", "skipped")]
    failed = [d for d in docs.values() if d["status"] == "failed"]
    invalid = [d for d in docs.values() if d["status"] == "invalid"]

    print("\n" + "=" * 60)
    print("CORPUS FETCH SUMMARY")
    print("=" * 60)
    print(f"  Total sources:   {len(docs)}")
    print(f"  Downloaded/OK:   {len(success)}")
    print(f"  Failed:          {len(failed)}")
    print(f"  Invalid:         {len(invalid)}")

    if failed:
        print("\n  FAILED — manual download required:")
        for d in failed:
            print(f"    [{d['id']}] {d['error']}")
            print(f"    URL: {d['url']}")

    if invalid:
        print("\n  INVALID — URL may have changed:")
        for d in invalid:
            print(f"    [{d['id']}] {d['error']}")
            print(f"    URL: {d['url']}")

    if failed or invalid:
        print("\n  ACTION: Update source_registry.py with correct URLs,")
        print("  then re-run the fetcher.")


# -------------------------------------------------------------------------
# Main entry point
# -------------------------------------------------------------------------

def run_fetch(priority: int = 1, force: bool = False):
    sources = get_by_priority(priority)
    manifest = load_manifest()

    # Prune stale entries — IDs removed from the registry entirely
    all_registry_ids = {s["id"] for s in SOURCE_REGISTRY}
    stale = [k for k in list(manifest["documents"]) if k not in all_registry_ids]
    for k in stale:
        del manifest["documents"][k]

    print(f"\nFetching corpus — priority <= {priority}, {len(sources)} sources")
    print(f"Output directory: {RAW_DIR}\n")

    for source in sources:
        result = fetch_document(source, force=force)
        manifest["documents"][source["id"]] = result

    save_manifest(manifest)
    print_manifest_summary(manifest)

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch Income Tax RAG corpus documents"
    )
    parser.add_argument(
        "--priority", type=int, default=1,
        help="Fetch sources at this priority level and below (1=base, 2=amendments, 3=all)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download even if file already exists"
    )
    args = parser.parse_args()

    run_fetch(priority=args.priority, force=args.force)
