"""
Test suite for corpus/fetcher.py
Run: python -m pytest tests/test_fetcher.py -v
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from corpus.fetcher import _validate_pdf, _build_result, load_manifest

def test_validate_rejects_html():
    html = b"<html><body>Login required</body></html>" * 100
    r = _validate_pdf(html, "TEST")
    assert not r["valid"] and "HTML" in r["reason"]

def test_validate_rejects_tiny_file():
    r = _validate_pdf(b"%PDF tiny", "TEST")
    assert not r["valid"] and "small" in r["reason"].lower()

def test_validate_accepts_valid_pdf():
    valid = b"%PDF-1.4\n" + b"x" * 60000
    r = _validate_pdf(valid, "TEST")
    assert r["valid"]

def test_manifest_structure():
    m = load_manifest()
    assert "version" in m and "documents" in m

def test_build_result_structure():
    source = {"id": "T", "label": "T", "url": "http://x", "priority": 1, "doc_type": "act"}
    r = _build_result(source, "failed", None, error="test")
    assert r["status"] == "failed" and r["sha256"] is None
