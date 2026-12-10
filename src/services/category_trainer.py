#!/usr/bin/env python3
"""
Category Classifier Training Service
====================================
Shared training logic used by both `scripts/train_category_classifier.py` and
FastAPI `POST /api/classify/retrain` so core training lives under `src/`.
Strictly enforces zero test-set leakage against `src/utils/legacy_dataset.py`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.core.category_classifier import CategoryClassifier
from src.core.fresh_implementations import create_space_insensitive_cleaner
from src.utils.legacy_dataset import load_legacy_products, stratified_split

logger = logging.getLogger(__name__)


def _fetch_approved_products_paginated(supabase_client, page_size: int = 1000) -> List[Dict[str, Any]]:
    """Fetch approved products with pagination (Supabase caps single queries at 1,000 rows)."""
    rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        res = (
            supabase_client.table("products")
            .select("sku, name_th, category_id")
            .eq("status", "approved")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = getattr(res, "data", None) or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def filter_approved_db_rows_against_test_split(
    db_rows: List[Dict[str, Any]],
    test_products: list,
    l1_ids: Set[str],
) -> Tuple[List[Tuple[str, str]], int]:
    """Keep only L1 approved DB products that do NOT appear in the legacy test split."""
    norm_proc = create_space_insensitive_cleaner()
    test_skus = {p.sku.strip() for p in test_products if p.sku and p.sku.strip()}
    test_names = {norm_proc.process(p.name) for p in test_products if p.name}

    accepted: List[Tuple[str, str]] = []
    excluded_leak = 0

    for row in db_rows:
        name = (row.get("name_th") or "").strip()
        cat_id = row.get("category_id")
        sku = (row.get("sku") or "").strip()
        if not name or not cat_id or cat_id not in l1_ids:
            continue

        if (sku and sku in test_skus) or (norm_proc.process(name) in test_names):
            excluded_leak += 1
            continue

        accepted.append((name, cat_id))

    return accepted, excluded_leak


def train_and_save_category_classifier(
    supabase_client,
    embedding_model,
    source: str = "train",
    include_approved_db: bool = False,
    output_path: Optional[Path | str] = None,
) -> Tuple[CategoryClassifier, Dict[str, Any]]:
    """Train CategoryClassifier on legacy train split (+ optional leak-filtered DB approved rows)."""
    nodes_res = supabase_client.table("taxonomy_nodes").select("id, name_th, parent_id").execute()
    nodes = getattr(nodes_res, "data", None) or []
    l1_nodes = [n for n in nodes if n.get("parent_id")]
    l1_ids = {n["id"] for n in l1_nodes}
    name_to_id = {n["name_th"]: n["id"] for n in l1_nodes}

    all_legacy = load_legacy_products()
    train_legacy, test_legacy = stratified_split(all_legacy)
    legacy_pool = train_legacy if source == "train" else all_legacy

    samples: List[Tuple[str, str]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    missing_categories: Set[str] = set()

    for p in legacy_pool:
        cid = name_to_id.get(p.sub_category)
        if not cid:
            missing_categories.add(p.sub_category)
            continue
        samples.append((p.name, cid))
        seen_pairs.add((p.name.strip(), cid))

    legacy_count = len(samples)
    approved_added = 0
    approved_excluded = 0

    if include_approved_db:
        db_rows = _fetch_approved_products_paginated(supabase_client)
        filtered_db, approved_excluded = filter_approved_db_rows_against_test_split(
            db_rows, test_legacy, l1_ids
        )
        for name, cid in filtered_db:
            key = (name.strip(), cid)
            if key not in seen_pairs:
                samples.append((name, cid))
                seen_pairs.add(key)
                approved_added += 1

    if missing_categories:
        logger.warning(f"Unmapped legacy categories ignored during training: {sorted(missing_categories)}")

    texts = [s[0] for s in samples]
    labels = [s[1] for s in samples]

    embeddings = np.asarray(embedding_model.encode(texts), dtype=np.float32)

    classifier = CategoryClassifier()
    meta = classifier.fit(
        embeddings=embeddings,
        category_ids=labels,
        source=f"{source}+approved_db" if include_approved_db else source,
        extra_metadata={
            "legacy_count": legacy_count,
            "approved_db_added": approved_added,
            "approved_db_excluded_test_leak": approved_excluded,
        },
    )
    saved_path = classifier.save(output_path)
    meta["model_path"] = str(saved_path)
    meta["size_kb"] = round(saved_path.stat().st_size / 1024.0, 1)
    return classifier, meta
