"""Unit tests for build_similarity_training_data.py
"""
import pytest
from scripts.build_similarity_training_data import filter_new_rows


def test_filter_new_rows_skips_existing_unordered_pairs():
    existing_pairs = {
        ("id-1", "id-2"),  # stored as sorted (id-1 < id-2)
    }

    candidates = [
        {"product_a_id": "id-1", "product_b_id": "id-2", "similarity_score": 0.95},
        {"product_a_id": "id-2", "product_b_id": "id-1", "similarity_score": 0.95},  # reversed
        {"product_a_id": "id-3", "product_b_id": "id-4", "similarity_score": 0.88},  # new
    ]

    filtered = filter_new_rows(candidates, existing_pairs)

    assert len(filtered) == 1
    assert filtered[0]["product_a_id"] == "id-3"
    assert filtered[0]["product_b_id"] == "id-4"


def test_filter_new_rows_deduplicates_within_candidates():
    existing_pairs = set()

    candidates = [
        {"product_a_id": "id-A", "product_b_id": "id-B", "similarity_score": 0.9},
        {"product_a_id": "id-B", "product_b_id": "id-A", "similarity_score": 0.9},  # duplicate of first
    ]

    filtered = filter_new_rows(candidates, existing_pairs)

    assert len(filtered) == 1
    assert filtered[0]["product_a_id"] == "id-A"
