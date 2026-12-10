"""Unit tests for SARA AM composition, pre-tokenized keywords, bounded scoring,
precision-gated auto-learning, and cache/retrain FastAPI routes."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pytest

from src.api.api_server import app
from src.api.routers.classify import _classify_keyword_based
from src.core.fresh_implementations import (
    ThaiTextProcessor,
    tokenize_thai,
    tokens_contain_token_seq,
)
from src.services.taxonomy_service import TaxonomyService


class TestSaraAmComposition:
    def test_composes_decomposed_sara_am_and_tone_marks(self):
        proc = ThaiTextProcessor(remove_all_spaces=False)
        decomposed = "น\u0e4d\u0e49าหนัก 1 กก."
        composed = "น้ำ\u0020".strip()  # น้ำ
        assert "น้ำหนัก" in proc.process(decomposed)
        assert proc.process("น\u0e4d\u0e49ายาล้างจาน") == proc.process("น้ำยาล้างจาน")
        assert proc.process("ก\u0e4d\u0e32ลัง") == proc.process("กำลัง")
        assert composed in proc.process("น\u0e4d\u0e49าดื่ม")


class TestKeywordScoringAndPreTokenization:
    def test_bounded_score_prevents_weak_rule_from_reaching_one(self):
        rules = [
            {
                "id": "r1",
                "category_id": "l1-1",
                "keywords": ["กาแฟ"],
                "priority": 5,
                "is_active": True,
                "_tokenized_keywords": [("กาแฟ", tuple(tokenize_thai("กาแฟ")))],
            },
            {
                "id": "r0",
                "category_id": "l0-root",
                "keywords": ["กาแฟ"],
                "priority": 10,
                "is_active": True,
                "_tokenized_keywords": [("กาแฟ", tuple(tokenize_thai("กาแฟ")))],
            },
        ]
        names = {"l1-1": "เครื่องดื่ม", "l0-root": "อาหารและเครื่องดื่ม"}

        res = _classify_keyword_based(
            "กาแฟ (altico) 200g",
            rules,
            names,
            top_k=5,
            l1_category_ids={"l1-1"},
        )
        assert len(res) == 1
        assert res[0]["category_id"] == "l1-1"
        # raw_score = (1 + 4/5.0) * 0.5 = 0.9 -> 0.9 / 3.0 = 0.3 (not inflated to 1.0!)
        assert res[0]["confidence"] == pytest.approx(0.3)

    def test_tokens_contain_token_seq_matches_contiguous_tokens_only(self):
        tokens = ["น้ำยา", "ล้างจาน", "ซันไลต์"]
        assert tokens_contain_token_seq(tokens, ("น้ำยา", "ล้างจาน"))
        assert not tokens_contain_token_seq(tokens, ("ล้างจาน", "น้ำยา"))


class _FakeTable:
    def __init__(self, rows):
        self._rows = rows
        self._filters = {}
        self._range = None
        self._op = "select"
        self._payload = None

    def select(self, *_args, **_kwargs):
        self._op = "select"
        return self

    def eq(self, col, val):
        self._filters[col] = val
        return self

    def range(self, start, end):
        self._range = (start, end)
        return self

    def insert(self, payload):
        self._op = "insert"
        self._payload = payload
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = payload
        return self

    def execute(self):
        if self._op == "insert":
            self._rows.append(self._payload)
            return SimpleNamespace(data=[self._payload])
        if self._op == "update":
            target_id = self._filters.get("id")
            for row in self._rows:
                if row.get("id") == target_id:
                    row.update(self._payload)
            return SimpleNamespace(data=[self._payload])

        matched = [
            r for r in self._rows
            if all(r.get(k) == v for k, v in self._filters.items())
        ]
        if self._range is not None:
            s, e = self._range
            matched = matched[s:e + 1]
        return SimpleNamespace(data=matched)


class _FakeSupabase:
    def __init__(self, tables):
        self.tables = tables

    def table(self, name):
        return _FakeTable(self.tables[name])


class TestPrecisionGatedAutoLearning:
    def test_skips_when_precision_or_support_below_threshold(self):
        sb = _FakeSupabase({
            "products": [
                {"name_th": "กล่องพลาสติก", "category_id": "cat-1", "status": "approved"},
                {"name_th": "จานพลาสติก", "category_id": "cat-2", "status": "approved"},
                {"name_th": "ชามพลาสติก", "category_id": "cat-3", "status": "approved"},
            ],
            "keyword_rules": [],
        })
        svc = TaxonomyService(sb)
        res = svc.learn_from_verified_product("ถังพลาสติก", "cat-1")
        assert res["status"] == "skipped"
        assert res["reason"] == "below_precision_gate"
        assert len(sb.tables["keyword_rules"]) == 0

    def test_accepts_high_precision_high_support_keyword_and_refreshes_cache(self):
        sb = _FakeSupabase({
            "products": [
                {"name_th": "ยาสีฟันคอลเกต 100g", "category_id": "cat-oral", "status": "approved"},
                {"name_th": "ยาสีฟันคอลเกต 150g", "category_id": "cat-oral", "status": "approved"},
                {"name_th": "ยาสีฟันคอลเกตเกลือ", "category_id": "cat-oral", "status": "approved"},
            ],
            "keyword_rules": [],
        })
        svc = TaxonomyService(sb)
        res = svc.learn_from_verified_product("ยาสีฟันคอลเกตมิ้นท์", "cat-oral")
        assert res["status"] == "created"
        assert "คอลเกต" in res["new_keywords"]
        # Cache refreshed immediately
        assert len(svc.keyword_rules) == 1
        assert "_tokenized_keywords" in svc.keyword_rules[0]


class TestCacheReloadAndRetrainEndpoints:
    def test_cache_reload_endpoint_returns_counts(self):
        client = TestClient(app)
        with patch(
            "src.api.routers.system.reload_classification_caches",
            return_value={
                "taxonomy_loaded": True,
                "categories": 134,
                "l1_categories": 118,
                "synonyms_loaded": True,
                "synonym_mappings": 20,
                "keyword_rules_loaded": True,
                "keyword_rules": 140,
                "logreg_loaded": True,
                "logreg_classes": 115,
            },
        ):
            resp = client.post("/api/v1/cache/reload")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["reloaded"]["logreg_loaded"] is True

    def test_classify_retrain_endpoint_returns_503_without_supabase(self):
        client = TestClient(app)
        with patch("src.api.routers.classify.get_supabase_client", return_value=None):
            resp = client.post("/api/classify/retrain")
        assert resp.status_code == 503

    def test_classify_retrain_endpoint_reports_the_gate(self):
        client = TestClient(app)
        fake_svc = MagicMock()
        fake_loop = MagicMock()
        fake_loop.retrain.return_value = {
            "status": "kept_current",
            "training": {"n_samples": 2508, "n_classes": 115},
            "test_split": {"current": {"top1_correct": 531, "total": 595},
                           "candidate": {"top1_correct": 530, "total": 595}},
            "auto_approve": {"min_confidence": 0.7, "items": 489, "wrong": 9,
                             "upper_bound": 0.0317, "enabled": True},
        }
        with (
            patch("src.api.routers.classify.get_supabase_client", return_value=MagicMock()),
            patch("src.api.routers.classify.get_taxonomy_service", return_value=fake_svc),
            patch("src.api.routers.classify.category_learning_loop", return_value=fake_loop),
        ):
            resp = client.post("/api/classify/retrain")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "kept_current"
        assert body["test_split"]["candidate"]["top1_correct"] == 530
        assert body["auto_approve"]["enabled"] is True
        fake_svc.load_taxonomy_nodes.assert_called_once()

    def test_classify_marks_auto_approve_only_when_the_model_earned_it(self):
        client = TestClient(app)
        earned = SimpleNamespace(is_trained=True, metadata={"auto_approve": {
            "min_confidence": 0.7, "items": 489, "wrong": 9, "upper_bound": 0.0317, "enabled": True}})
        answers = {"สูง": 0.82, "ต่ำ": 0.55}

        def fake_run(product_name, method, top_k, taxonomy_service, embedding_model, category_classifier=None):
            return [{"category_id": "c1", "category_name": "หมวด", "confidence": answers[product_name],
                     "method": method, "matched_keyword": None}]

        with (
            patch("src.api.routers.classify.get_taxonomy_service", return_value=MagicMock()),
            patch("src.api.routers.classify.initialize_embedding_model", return_value=MagicMock()),
            patch("src.api.routers.classify.get_category_classifier", return_value=earned),
            patch("src.api.routers.classify._run_classification", side_effect=fake_run),
        ):
            high = client.post("/api/classify/category", json={"product_name": "สูง"}).json()
            low = client.post("/api/classify/category", json={"product_name": "ต่ำ"}).json()
            keyword = client.post("/api/classify/category", json={"product_name": "สูง", "method": "keyword"}).json()
        assert high["auto_approve"] is True
        assert low["auto_approve"] is False
        assert keyword["auto_approve"] is False
