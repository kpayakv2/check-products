"""Unit tests for plan_consolidation logic in scripts/resolve_duplicate_pairs.py
"""
import pytest
from scripts.resolve_duplicate_pairs import plan_consolidation, ConsolidationPlan


def test_plan_consolidation_single_pair():
    rows = [
        {
            "id": "cosine-1",
            "product_a_id": "prod-A",
            "product_b_id": "prod-B",
            "similarity_score": 0.95,
            "match_type": "semantic",
            "algorithm": "cosine",
            "is_duplicate": True,
            "reviewed": True,
            "reviewed_at": "2026-10-11T10:00:00Z",
            "metadata": {
                "resolved_action": "merge",
                "keep_product_id": "prod-A",
                "removed_product_id": "prod-B",
            },
        },
        {
            "id": "scan-1",
            "product_a_id": "prod-B",
            "product_b_id": "prod-A",
            "similarity_score": 0.88,
            "match_type": "auto_duplicate",
            "algorithm": "legacy_embedding_scan",
            "is_duplicate": False,
            "reviewed": False,
            "reviewed_at": None,
            "metadata": {
                "product_a_name": "ชื่อ B",
                "product_b_name": "ชื่อ A",
            },
        },
    ]

    plan = plan_consolidation(rows)

    assert len(plan.updates) == 1
    assert len(plan.deletions) == 1
    assert len(plan.skipped_groups) == 0

    # The scan row is preserved and updated
    update = plan.updates[0]
    assert update["target_id"] == "scan-1"
    assert update["payload"]["reviewed"] is True
    assert update["payload"]["is_duplicate"] is True
    assert update["payload"]["reviewed_at"] == "2026-10-11T10:00:00Z"
    
    # Metadata includes both scan data and human review data
    meta = update["payload"]["metadata"]
    assert meta["product_a_name"] == "ชื่อ B"
    assert meta["resolved_action"] == "merge"
    assert meta["keep_product_id"] == "prod-A"
    assert meta["live_similarity_score"] == 0.95

    # The cosine row is deleted
    deletion = plan.deletions[0]
    assert deletion["id"] == "cosine-1"


def test_plan_consolidation_keeps_both_decision():
    rows = [
        {
            "id": "cosine-2",
            "product_a_id": "prod-1",
            "product_b_id": "prod-2",
            "similarity_score": 0.85,
            "match_type": "semantic",
            "algorithm": "cosine",
            "is_duplicate": False,
            "reviewed": True,
            "reviewed_at": "2026-10-11T11:00:00Z",
            "metadata": {
                "resolved_action": "keep_both",
            },
        },
        {
            "id": "scan-2",
            "product_a_id": "prod-1",
            "product_b_id": "prod-2",
            "similarity_score": 0.85,
            "match_type": "auto_duplicate",
            "algorithm": "legacy_embedding_scan",
            "is_duplicate": False,
            "reviewed": False,
            "metadata": {},
        },
    ]

    plan = plan_consolidation(rows)

    assert len(plan.updates) == 1
    assert len(plan.deletions) == 1
    update = plan.updates[0]
    assert update["target_id"] == "scan-2"
    assert update["payload"]["is_duplicate"] is False
    assert update["payload"]["reviewed"] is True
    assert update["payload"]["metadata"]["resolved_action"] == "keep_both"


def test_plan_consolidation_ignores_single_rows():
    rows = [
        {
            "id": "scan-alone",
            "product_a_id": "prod-X",
            "product_b_id": "prod-Y",
            "similarity_score": 0.75,
            "algorithm": "legacy_embedding_scan",
            "reviewed": False,
        }
    ]

    plan = plan_consolidation(rows)
    assert len(plan.updates) == 0
    assert len(plan.deletions) == 0
