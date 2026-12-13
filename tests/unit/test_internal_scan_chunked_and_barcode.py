"""TDD tests for chunked cosine similarity, product evidence fields, and exact EAN-13 import dedup."""
from __future__ import annotations

from types import SimpleNamespace
from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from src.api.models import InternalDuplicatePair
from src.api.routers import internal_match


def test_chunked_cosine_matches_full_matrix_exactly():
    rng = np.random.default_rng(20261207)
    raw = rng.normal(size=(1100, 16)).astype(np.float32)
    # Inject a few near-identical rows so there are definite hits above 0.90
    raw[10] = raw[5] + 0.01
    raw[999] = raw[511] + 0.01
    raw[1099] = raw[0]
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    emb = raw / norms

    full_mat = np.dot(emb, emb.T)
    triu = np.triu(np.ones_like(full_mat, dtype=bool), k=1)
    exp_i, exp_j = np.where((full_mat >= 0.85) & triu)
    expected = {(int(i), int(j)): float(full_mat[i, j]) for i, j in zip(exp_i, exp_j)}

    got_i, got_j, got_scores = internal_match.find_cosine_pairs_chunked(emb, threshold=0.85, chunk_size=128)
    actual = {(int(i), int(j)): float(s) for i, j, s in zip(got_i, got_j, got_scores)}

    assert set(actual.keys()) == set(expected.keys())
    assert len(actual) >= 3
    for k in expected:
        assert np.isclose(actual[k], expected[k], atol=1e-6)


def test_scan_internal_includes_evidence_price_cost_barcode_warnings(monkeypatch):
    products = [
        {
            "id": "p1",
            "name_th": "สบู่อิงอร 85g",
            "sku": "S1",
            "category_id": "c1",
            "price": 29.0,
            "cost": 18.5,
            "barcode": "8850000000001",
            "metadata": {"data_warnings": ["cost_exceeds_price"]},
        },
        {
            "id": "p2",
            "name_th": "สบู่อิงอร 85 กรัม",
            "sku": "S2",
            "category_id": "c1",
            "price": 35.0,
            "cost": 20.0,
            "barcode": "8850000000002",
            "metadata": {"data_warnings": ["barcode_non_ean13"]},
        },
    ]

    class _Query:
        def __init__(self, rows):
            self._rows = rows

        def select(self, *_):
            return self

        def eq(self, *_):
            return self

        def order(self, *_):
            return self

        def range(self, *_):
            return self

        def execute(self):
            return SimpleNamespace(data=self._rows)

    class _Supabase:
        def table(self, name):
            if name == "taxonomy_nodes":
                return _Query([{"id": "c1", "name_th": "สบู่"}])
            if name == "similarity_matches":
                return _Query([])
            if name == "products":
                return _Query(products)
            raise AssertionError(name)

    monkeypatch.setattr(internal_match, "get_taxonomy_service", lambda: SimpleNamespace(supabase=_Supabase()))
    monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: None)
    monkeypatch.setattr(internal_match, "initialize_dedup_embedding_model", lambda: object())
    monkeypatch.setattr(
        internal_match,
        "encode_dedup_texts",
        lambda *_args, **_kwargs: np.array([[1.0, 0.0], [0.99, 0.14106736]], dtype=np.float32),
    )

    internal_match.SCAN_TASKS["t-ev"] = {"status": "pending", "progress": 0, "message": "", "result": None, "error": None}
    internal_match.run_scan_task_background("t-ev", threshold=0.90, limit=50)

    res = internal_match.SCAN_TASKS["t-ev"]["result"]
    assert res["pairs_found"] == 1
    pair = InternalDuplicatePair(**res["results"][0])
    assert pair.price_a == 29.0
    assert pair.price_b == 35.0
    assert pair.cost_a == 18.5
    assert pair.cost_b == 20.0
    assert pair.barcode_a == "8850000000001"
    assert pair.barcode_b == "8850000000002"
    assert pair.warnings_a == ["cost_exceeds_price"]
    assert pair.warnings_b == ["barcode_non_ean13"]


def test_import_dedup_matches_exact_barcode_ean8_and_alt_barcodes(monkeypatch):
    stock = [
        {
            "id": "stk-1",
            "name_th": "ถังปูน 15 สี BP",
            "price": 139.0,
            "cost": 83.0,
            "barcode": "8859411901435",
            "metadata": {"alt_barcodes": ["42429357"]},
        },
        {
            "id": "stk-2",
            "name_th": "กะละมัง 549 สี SMK",
            "price": 49.0,
            "cost": 28.0,
            "barcode": "123456",  # short < 8 digits: must NOT trigger exact barcode match
            "metadata": {},
        },
        {
            "id": "stk-3",
            "name_th": "ช้อนสแตนเลส",
            "price": 20.0,
            "cost": 10.0,
            "barcode": "30000978",  # valid 8-digit EAN-8
            "metadata": {},
        },
    ]

    class _Query:
        def select(self, *_):
            return self

        def eq(self, *_):
            return self

        def order(self, *_):
            return self

        def range(self, *_):
            return self

        def execute(self):
            return SimpleNamespace(data=stock)

    class _Supabase:
        def table(self, name):
            assert name == "products"
            return _Query()

    encoded_inputs = []

    def _fake_encode(_model, texts, use_cache=True):
        if not use_cache:
            encoded_inputs.extend(texts)
            return np.array([[0.0, 1.0, 0.0] for _ in texts], dtype=np.float32)
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr(internal_match, "get_supabase_client", lambda: _Supabase())
    monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: None)
    monkeypatch.setattr(internal_match, "initialize_dedup_embedding_model", lambda: object())
    monkeypatch.setattr(internal_match, "encode_dedup_texts", _fake_encode)

    app = FastAPI()
    app.include_router(internal_match.router)
    client = TestClient(app)

    res = client.post(
        "/api/v1/match/import-dedup",
        json={
            "products": [
                "ถังน้ำ 15 ลิตร",       # matches stk-1 primary EAN-13
                "กะละมัง 549 สี SMK",    # short barcode '123456' -> embedding
                "ถังปูน บาร์โค้ดสำรอง", # matches stk-1 alt_barcodes EAN-8
                "ช้อนสแตนเลส แพ็ค",      # matches stk-3 primary EAN-8
            ],
            "barcodes": ["8859411901435", "123456", "42429357", "30000978"],
            "threshold": 0.75,
        },
    )
    assert res.status_code == 200
    matches = res.json()["results"]
    assert len(matches) == 4

    m0, m1, m2, m3 = matches
    assert m0["matchedBy"] == "barcode_exact"
    assert m0["oldProductId"] == "stk-1"
    assert m0["reason"] == "ตรงบาร์โค้ด (8859411901435)"

    assert m1["matchedBy"] == "embedding"
    assert m1["oldProductId"] == "stk-2"
    assert m1["oldBarcode"] == "123456"

    assert m2["matchedBy"] == "barcode_exact"
    assert m2["oldProductId"] == "stk-1"
    assert m2["reason"] == "ตรงบาร์โค้ด (42429357)"

    assert m3["matchedBy"] == "barcode_exact"
    assert m3["oldProductId"] == "stk-3"
    assert m3["reason"] == "ตรงบาร์โค้ด (30000978)"

    assert len(encoded_inputs) == 1

    bad = client.post(
        "/api/v1/match/import-dedup",
        json={
            "products": ["A", "B"],
            "barcodes": ["8859411901435"],
        },
    )
    assert bad.status_code == 422
