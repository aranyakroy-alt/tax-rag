"""
Conversation pipeline test suite
Run: python -m pytest tests/test_conversation.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_dimensions_structure():
    from conversation.dimensions import DIMENSIONS, BLOCKING_PRIORITY
    blocking = [k for k,v in DIMENSIONS.items() if v["blocking"]]
    assert set(BLOCKING_PRIORITY) == set(blocking)
    for k,v in DIMENSIONS.items():
        assert "blocking" in v and "question" in v
        assert len(v["question"]) > 20, f"{k} question too short"
    print(f"  {len(blocking)} blocking, {len(DIMENSIONS)-len(blocking)} non-blocking")

def test_golden_situations_use_defined_dimensions():
    from conversation.dimensions import DIMENSIONS
    from evaluation.golden_dataset import GOLDEN_DATASET
    dim_keys = set(DIMENSIONS.keys())
    for s in GOLDEN_DATASET:
        for k in s["blocking_dimensions"]:
            assert k in dim_keys, f"{s['id']} uses undefined dimension '{k}'"
    print(f"  All {len(GOLDEN_DATASET)} golden situations use defined dimensions")

def test_extract_gd001_old_regime():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("I am salaried at 12 lakhs, PPF 1.5L, NPS 50K, old regime.")
    assert r["tax_regime"] == "old", f"Expected old, got {r['tax_regime']}"
    assert r["income_type"] == "salaried"
    print(f"  GD_001: {r}")

def test_extract_gd003_new_regime():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("Salaried 15L, considering new tax regime FY 2025-26.")
    assert r["tax_regime"] == "new", f"Expected new, got {r['tax_regime']}"
    print(f"  GD_003: {r}")

def test_extract_gd010_nri():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("Indian citizen in Dubai, 130 days in India, Indian income 20L.")
    assert r.get("residential_status") in ("nri","nri_test","rnor")
    print(f"  GD_010: {r}")

def test_extract_ambiguous_regime_is_null():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("Freelance consultant, 40L digital receipts, no investments.")
    assert r.get("tax_regime") is None, f"Regime should be null: {r['tax_regime']}"
    print(f"  GD_002 ambiguous: regime=null (correct)")

def test_no_hallucination_on_vague_input():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("I earn money and pay taxes.")
    nulls = sum(1 for v in r.values() if v is None)
    assert nulls >= len(r) * 0.7, f"Too few nulls on vague input: {r}"
    print(f"  Vague input: {nulls}/{len(r)} null (no hallucination)")

def test_asks_regime_first():
    from conversation.clarity_agent import get_next_action
    r = get_next_action({"tax_regime":None,"income_type":"salaried",
                         "residential_status":"resident"}, "I am salaried.", 0)
    assert r["action"] == "clarify" and r["dimension"] == "tax_regime"
    print(f"  Asks regime first: {r['question'][:60]}...")

def test_proceeds_when_clear():
    from conversation.clarity_agent import get_next_action
    r = get_next_action({"tax_regime":"old","income_type":"salaried",
                         "residential_status":"resident"}, "Old regime salaried.", 0)
    assert r["action"] == "proceed"
    print("  Clear situation → proceed")

def test_hard_cap_at_3_turns():
    from conversation.clarity_agent import get_next_action
    r = get_next_action({"tax_regime":None,"income_type":None,
                         "residential_status":None}, "I pay taxes.", 3)
    assert r["action"] == "proceed", f"Should force proceed at turn 3, got {r}"
    print("  Turn 3 → forced proceed")
