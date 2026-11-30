"""Unit tests for scripts/prepare_colab_finetune_data.py."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.prepare_colab_finetune_data import (
    BASE_MODEL_NAME,
    EXPECTED_DIM,
    build_finetune_dataset,
    export_dataset,
)
from src.utils.legacy_dataset import load_legacy_products, stratified_split


def _sym_key(record: dict) -> tuple[str, str]:
    a = record["cleaned_a"]
    b = record["cleaned_b"]
    return (min(a, b), max(a, b))


def test_classification_test_matches_heldout_split_and_has_no_name_leakage():
    bundle = build_finetune_dataset()
    _, expected_test = stratified_split(load_legacy_products(), test_ratio=0.2, seed=42)

    cls_test = bundle["classification_test"]
    cls_train = bundle["classification_train"]

    assert len(cls_test) == 595
    assert [r["name"] for r in cls_test] == [p.name for p in expected_test]
    assert [r["sub_category"] for r in cls_test] == [p.sub_category for p in expected_test]

    train_names = {r["name"] for r in cls_train}
    test_names = {r["name"] for r in cls_test}
    assert train_names.isdisjoint(test_names)
    assert bundle["metadata"]["expected_dim"] == EXPECTED_DIM == 384
    assert bundle["metadata"]["base_model"] == BASE_MODEL_NAME


def test_categories_cover_every_test_subcategory():
    bundle = build_finetune_dataset()
    cat_subs = {c["sub_category"] for c in bundle["categories"]}
    test_subs = {r["sub_category"] for r in bundle["classification_test"]}

    assert len(cat_subs) == 115
    assert test_subs.issubset(cat_subs)


def test_dedup_splits_are_non_overlapping_and_balanced():
    bundle = build_finetune_dataset()
    dedup_train = bundle["dedup_train"]
    dedup_test = bundle["dedup_test"]

    train_keys = {_sym_key(r) for r in dedup_train}
    test_keys = {_sym_key(r) for r in dedup_test}
    assert train_keys.isdisjoint(test_keys)

    # Every record must be binary (no 'unsure') and non-exact after cleaning
    for rec in dedup_train + dedup_test:
        assert rec["label"] in (0, 1)
        assert rec["cleaned_a"] != rec["cleaned_b"]

    test_pos = sum(1 for r in dedup_test if r["label"] == 1)
    test_neg = sum(1 for r in dedup_test if r["label"] == 0)
    train_pos = sum(1 for r in dedup_train if r["label"] == 1)
    train_neg = sum(1 for r in dedup_train if r["label"] == 0)

    assert test_pos >= 20
    assert test_neg >= 70
    assert train_pos >= 50
    assert train_neg >= 200


def test_export_dataset_writes_valid_json_and_drive_copy(tmp_path: Path):
    out_file = tmp_path / "out" / "finetune_dataset.json"
    drive_dir = tmp_path / "drive"

    bundle = export_dataset(out_file, drive_dir=drive_dir)
    assert out_file.exists()
    drive_copy = drive_dir / "data" / "finetune_dataset.json"
    assert drive_copy.exists()

    loaded = json.loads(drive_copy.read_text(encoding="utf-8"))
    assert loaded["metadata"] == bundle["metadata"]
