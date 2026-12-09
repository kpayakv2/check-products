"""Unit tests for 384-dim CategoryClassifier and zero-leakage trainer helpers."""
from __future__ import annotations

import numpy as np
import pytest

from src.core.category_classifier import CategoryClassifier
from src.services.category_trainer import filter_approved_db_rows_against_test_split
from src.utils.legacy_dataset import LegacyProduct


def _make_unit_embeddings(n_per_class: int = 12, dim: int = 384):
    rng = np.random.default_rng(42)
    c1 = np.zeros(dim, dtype=np.float32)
    c1[0] = 1.0
    c2 = np.zeros(dim, dtype=np.float32)
    c2[1] = 1.0

    X1 = c1 + rng.normal(0, 0.05, size=(n_per_class, dim)).astype(np.float32)
    X2 = c2 + rng.normal(0, 0.05, size=(n_per_class, dim)).astype(np.float32)
    X = np.vstack([X1, X2])
    y = ["cat-a"] * n_per_class + ["cat-b"] * n_per_class
    return X, y, c1, c2


class TestCategoryClassifier:
    def test_fit_predict_save_load_roundtrip(self, tmp_path):
        X, y, c1, c2 = _make_unit_embeddings()
        clf = CategoryClassifier()
        meta = clf.fit(X, y, source="unit_test")

        assert clf.is_trained
        assert meta["n_samples"] == 24
        assert meta["n_classes"] == 2
        assert meta["embedding_dim"] == 384

        model_file = clf.save(tmp_path / "logreg.joblib")
        loaded = CategoryClassifier.load(model_file)

        scores = loaded.predict_proba_map(c1, l1_centroids={"cat-a": c1, "cat-b": c2})
        assert scores["cat-a"] > 0.8
        assert scores["cat-b"] < 0.2

    def test_cold_start_fallback_predicts_unseen_l1_node_only_when_strongly_similar(self):
        X, y, c1, c2 = _make_unit_embeddings()
        clf = CategoryClassifier()
        clf.fit(X, y)

        c_new = np.zeros(384, dtype=np.float32)
        c_new[2] = 1.0
        l1_centroids = {"cat-a": c1, "cat-b": c2, "cat-cold": c_new}

        # When query is clearly cat-a, cold-start node must NOT hijack
        scores_a = clf.predict_proba_map(c1, l1_centroids=l1_centroids)
        assert max(scores_a, key=scores_a.get) == "cat-a"
        assert scores_a["cat-cold"] == pytest.approx(0.0)

        # When query strongly matches the new cold-start centroid (sim=1.0), it wins
        scores_cold = clf.predict_proba_map(c_new, l1_centroids=l1_centroids)
        assert max(scores_cold, key=scores_cold.get) == "cat-cold"
        assert scores_cold["cat-cold"] == pytest.approx(1.0)

    def test_rejects_wrong_dimension(self):
        clf = CategoryClassifier()
        with pytest.raises(ValueError, match="384"):
            clf.fit(np.ones((12, 128), dtype=np.float32), ["a"] * 6 + ["b"] * 6)


class TestZeroLeakageApprovedDbFilter:
    def test_excludes_test_split_by_sku_or_normalized_name_and_non_l1(self):
        test_products = [
            LegacyProduct(
                sku="SKU-TEST-1",
                name="ยาสีฟัน คอลเกต 150 กรัม",
                clean_name="ยาสีฟัน คอลเกต 150 กรัม",
                main_category="ของใช้ส่วนตัว",
                sub_category="ผลิตภัณฑ์ดูแลช่องปาก",
            ),
            LegacyProduct(
                sku="",
                name="ช้อนสแตนเลส (แพ็ค 6)",
                clean_name="ช้อนสแตนเลส",
                main_category="เครื่องครัว",
                sub_category="ช้อนส้อม",
            ),
        ]
        db_rows = [
            # Leaked by SKU
            {"sku": "SKU-TEST-1", "name_th": "ชื่อต่างกัน", "category_id": "l1-1"},
            # Leaked by normalized name (spaces/punctuation removed)
            {"sku": "OTHER-SKU", "name_th": "ช้อนสแตนเลส แพ็ค 6", "category_id": "l1-1"},
            # Non-L1 category (ignored)
            {"sku": "SKU-OK-2", "name_th": "จานกระเบื้อง", "category_id": "l0-root"},
            # Clean approved L1 row (kept)
            {"sku": "SKU-OK-1", "name_th": "ไม้แขวนเสื้อสแตนเลส", "category_id": "l1-2"},
        ]

        accepted, excluded = filter_approved_db_rows_against_test_split(
            db_rows=db_rows,
            test_products=test_products,
            l1_ids={"l1-1", "l1-2"},
        )
        assert excluded == 2
        assert accepted == [("ไม้แขวนเสื้อสแตนเลส", "l1-2")]
