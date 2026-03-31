"""
End-to-end pipeline tests
Run: python -m pytest tests/test_pipeline.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

def _fresh_session():
    return {"entity_map":{},"turn_count":0,"clarification_history":[],"situation_text":""}

def test_gd001_returns_answer():
    from main import run_pipeline
    from evaluation.golden_dataset import GOLDEN_DATASET
    gd1 = next(s for s in GOLDEN_DATASET if s["id"]=="GD_001")
    r = run_pipeline(gd1["situation"], _fresh_session())
    assert r["type"] == "answer", f"Expected answer, got clarification: {r.get('question')}"
    sections = [s.get("section","") for s in r.get("applicable_sections",[])]
    assert any("80C" in s for s in sections), f"80C missing: {sections}"
    print(f"  GD_001: answer with {len(sections)} sections")

def test_ambiguous_triggers_clarification():
    from main import run_pipeline
    r = run_pipeline("I earn 12 lakhs. What deductions can I claim?", _fresh_session())
    assert r["type"] == "clarification"
    assert "regime" in r["question"].lower()
    print(f"  Ambiguous → clarification: {r['question'][:60]}...")

def test_gd003_no_regime_mixing():
    from main import run_pipeline
    from evaluation.golden_dataset import GOLDEN_DATASET
    from evaluation.regime_checker import check_regime_consistency, OLD_REGIME_ONLY
    gd3 = next(s for s in GOLDEN_DATASET if s["id"]=="GD_003")
    session = _fresh_session()
    r = run_pipeline(gd3["situation"], session)
    if r["type"] == "clarification":
        session["entity_map"]["tax_regime"] = "new"
        session["turn_count"] = 1
        r = run_pipeline(gd3["situation"], session)
    if r["type"] == "answer":
        answer_text = r.get("reasoning","") + str(r.get("applicable_sections",""))
        titles = [s.get("section","") for s in r.get("applicable_sections",[])]
        score = check_regime_consistency({"tax_regime":"new"}, answer_text, titles)
        assert score == 1.00, f"REGIME VIOLATION in GD_003: {titles}"
        print("  GD_003 regime boundary: PASSED")

def test_session_persists_across_turns():
    from main import run_pipeline
    session = _fresh_session()
    run_pipeline("I earn 12 lakhs. What deductions?", session)
    t1 = session["turn_count"]
    run_pipeline("I use the old regime.", session)
    assert session["turn_count"] > t1
    assert session["entity_map"].get("tax_regime") is not None
    print(f"  Session: turn_count={session['turn_count']}, map={session['entity_map']}")
