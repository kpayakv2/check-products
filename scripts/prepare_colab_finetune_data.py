#!/usr/bin/env python3
"""Prepare a zero-leakage multi-task fine-tuning dataset bundle for Google Colab.

Exports:
1. Category classification train/test splits from `src/utils/legacy_dataset.py`
   (same deterministic seed=42 split as `test_classification_accuracy.py`, plus
   name-overlap filtering so no test product name leaks into training).
2. Human-labelled deduplication train/test splits from
   `tests/fixtures/dedup_human_labels_v2.json` and `dedup_human_labels_v1.json`,
   normalized via `create_space_insensitive_cleaner()` and symmetrically
   deduplicated so no unordered pair crosses train/test.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.core.fresh_implementations import ThaiTextProcessor, create_space_insensitive_cleaner
from src.utils.legacy_dataset import LegacyProduct, load_legacy_products, stratified_split

DEFAULT_OUTPUT = BASE_DIR / ".scratch" / "colab-finetune" / "finetune_dataset.json"
V1_FIXTURE = BASE_DIR / "tests" / "fixtures" / "dedup_human_labels_v1.json"
V2_FIXTURE = BASE_DIR / "tests" / "fixtures" / "dedup_human_labels_v2.json"

BASE_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EXPECTED_DIM = 384


def _format_legacy_item(product: LegacyProduct) -> Dict[str, str]:
    """Serialize a LegacyProduct into the training/evaluation record shape."""
    return {
        "sku": product.sku,
        "name": product.name,
        "clean_name": product.clean_name,
        "sub_category": product.sub_category,
        "main_category": product.main_category,
        "label_text": f"{product.sub_category} ({product.main_category})",
    }


def _extract_dedup_pairs(
    rows: Sequence[Dict[str, Any]],
    verdict_map: Dict[str, int],
    processor: ThaiTextProcessor,
    source_name: str,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Normalize, drop exact matches, and symmetrically deduplicate labelled pairs."""
    unique_pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in rows:
        verdict = row.get("human_verdict")
        if verdict not in verdict_map:
            continue

        name_a = str(row.get("name_a") or "").strip()
        name_b = str(row.get("name_b") or "").strip()
        if not (name_a and name_b):
            continue

        cleaned_a = processor.process(name_a)
        cleaned_b = processor.process(name_b)
        if not (cleaned_a and cleaned_b) or cleaned_a == cleaned_b:
            continue

        pair_key = (min(cleaned_a, cleaned_b), max(cleaned_a, cleaned_b))
        if pair_key in unique_pairs:
            continue

        unique_pairs[pair_key] = {
            "name_a": name_a,
            "name_b": name_b,
            "cleaned_a": cleaned_a,
            "cleaned_b": cleaned_b,
            "label": verdict_map[verdict],
            "source": source_name,
        }
    return unique_pairs


def _stratified_pair_split(
    pairs_by_key: Dict[Tuple[str, str], Dict[str, Any]],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], set[Tuple[str, str]]]:
    """Deterministically split unique pairs into train/test stratified by label."""
    if not 0 < test_ratio < 1:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")

    by_label: Dict[int, List[Tuple[Tuple[str, str], Dict[str, Any]]]] = defaultdict(list)
    for key in sorted(pairs_by_key):
        record = pairs_by_key[key]
        by_label[int(record["label"])].append((key, record))

    rng = random.Random(seed)
    train_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []
    test_keys: set[Tuple[str, str]] = set()

    for label in sorted(by_label):
        group = list(by_label[label])
        rng.shuffle(group)
        n_test = max(1, int(len(group) * test_ratio)) if len(group) >= 2 else 0
        for key, rec in group[:n_test]:
            test_records.append(rec)
            test_keys.add(key)
        for _, rec in group[n_test:]:
            train_records.append(rec)

    return train_records, test_records, test_keys


def build_finetune_dataset(
    legacy_path: Optional[Path] = None,
    v1_path: Path = V1_FIXTURE,
    v2_path: Path = V2_FIXTURE,
    seed: int = 42,
    dedup_test_ratio: float = 0.25,
) -> Dict[str, Any]:
    """Build the complete train/test bundle with strict zero-leakage guarantees."""
    legacy_products = load_legacy_products(legacy_path)
    raw_train, raw_test = stratified_split(legacy_products, test_ratio=0.2, seed=seed)

    classification_test = [_format_legacy_item(p) for p in raw_test]
    test_names = {p.name for p in raw_test}
    filtered_train = [p for p in raw_train if p.name not in test_names]
    classification_train = [_format_legacy_item(p) for p in filtered_train]

    # Build canonical category list covering all legacy categories.
    category_map: Dict[str, Dict[str, str]] = {}
    for p in legacy_products:
        if p.sub_category not in category_map:
            category_map[p.sub_category] = {
                "sub_category": p.sub_category,
                "main_category": p.main_category,
                "label_text": f"{p.sub_category} ({p.main_category})",
            }
    categories = [category_map[k] for k in sorted(category_map)]

    processor = create_space_insensitive_cleaner()

    with open(v2_path, "r", encoding="utf-8") as f:
        v2_rows = json.load(f)
    with open(v1_path, "r", encoding="utf-8") as f:
        v1_rows = json.load(f)

    v2_pairs = _extract_dedup_pairs(
        v2_rows,
        verdict_map={"same": 1, "diff": 0},
        processor=processor,
        source_name="v2",
    )
    v1_pairs = _extract_dedup_pairs(
        v1_rows,
        verdict_map={"สินค้าซ้ำ": 1, "คนละสินค้า": 0},
        processor=processor,
        source_name="v1",
    )

    dedup_v2_train, dedup_test, dedup_test_keys = _stratified_pair_split(
        v2_pairs,
        test_ratio=dedup_test_ratio,
        seed=seed,
    )

    v2_train_keys = {
        (min(r["cleaned_a"], r["cleaned_b"]), max(r["cleaned_a"], r["cleaned_b"]))
        for r in dedup_v2_train
    }
    dedup_train = list(dedup_v2_train)
    for key in sorted(v1_pairs):
        if key in dedup_test_keys or key in v2_train_keys:
            continue
        dedup_train.append(v1_pairs[key])

    metadata = {
        "seed": seed,
        "base_model": BASE_MODEL_NAME,
        "expected_dim": EXPECTED_DIM,
        "legacy_total": len(legacy_products),
        "classification_train_raw_count": len(raw_train),
        "classification_train_count": len(classification_train),
        "classification_train_dropped_overlap": len(raw_train) - len(classification_train),
        "classification_test_count": len(classification_test),
        "categories_count": len(categories),
        "dedup_test_ratio": dedup_test_ratio,
        "dedup_train_count": len(dedup_train),
        "dedup_train_pos": sum(1 for r in dedup_train if r["label"] == 1),
        "dedup_train_neg": sum(1 for r in dedup_train if r["label"] == 0),
        "dedup_test_count": len(dedup_test),
        "dedup_test_pos": sum(1 for r in dedup_test if r["label"] == 1),
        "dedup_test_neg": sum(1 for r in dedup_test if r["label"] == 0),
    }

    return {
        "metadata": metadata,
        "categories": categories,
        "classification_train": classification_train,
        "classification_test": classification_test,
        "dedup_train": dedup_train,
        "dedup_test": dedup_test,
    }


def export_dataset(output_path: Path, drive_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Generate dataset JSON at `output_path` and optionally copy to `drive_dir/data/`."""
    bundle = build_finetune_dataset()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)

    if drive_dir is not None:
        drive_data_dir = drive_dir / "data"
        drive_data_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_path, drive_data_dir / output_path.name)

    return bundle


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Export zero-leakage fine-tuning dataset for Google Colab."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination JSON path (default: .scratch/colab-finetune/finetune_dataset.json)",
    )
    parser.add_argument(
        "--drive-dir",
        type=Path,
        default=None,
        help="Optional Google Drive project folder (copies JSON to <drive-dir>/data/)",
    )
    args = parser.parse_args()

    bundle = export_dataset(args.output, drive_dir=args.drive_dir)
    meta = bundle["metadata"]
    print(f"Exported dataset to: {args.output}")
    if args.drive_dir is not None:
        print(f"Copied dataset to:   {args.drive_dir / 'data' / args.output.name}")
    print(
        f"Classification: train={meta['classification_train_count']} "
        f"(dropped {meta['classification_train_dropped_overlap']} overlapping names), "
        f"test={meta['classification_test_count']}, categories={meta['categories_count']}"
    )
    print(
        f"Dedup:          train={meta['dedup_train_count']} "
        f"(pos={meta['dedup_train_pos']}, neg={meta['dedup_train_neg']}), "
        f"test={meta['dedup_test_count']} "
        f"(pos={meta['dedup_test_pos']}, neg={meta['dedup_test_neg']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
