"""การสแกนหาสินค้าซ้ำในสตอก ต้องไม่ซ่อนคู่จากคน และต้องบอกว่าคัดอะไรออกไปเท่าไร

ตั๋ว 02 (.scratch/dedup-evidence-and-ml-filter/issues/02-ml-filter-hides-duplicates.md):
สแกนที่ 0.90 เจอ 250 คู่ หน้าจอซ่อน 216 คู่ที่ ML เดาว่าคนละชิ้น รวมของซ้ำที่คนยืนยันแล้ว
(`แป้งแคร์สีชมพู` ↔ `แป้งแคร์ชมพู`) และตัดที่เพดาน 100 คู่โดยไม่บอก

ตัดสินแล้ว: ML ไม่ซ่อน แค่ติดป้ายและเรียงไว้ท้าย · ผลสแกนบอกตัวเลขสรุปทุกชั้น
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.api.routers import internal_match

# สามกลุ่มที่ไม่ข้องกัน แต่ละกลุ่มอยู่คนละแกนของ embedding จึงคล้ายกันแค่ภายในกลุ่ม
PRODUCTS = [
    # ML เดาว่าคนละชิ้น ทั้งที่คนยืนยันแล้วว่าซ้ำ — คะแนนสูงสุดของชุด
    {"id": "a", "name_th": "แป้งแคร์สีชมพู", "sku": "A", "category_id": "c1"},
    {"id": "b", "name_th": "แป้งแคร์ชมพู", "sku": "B", "category_id": "c1"},
    # กฎตัวเลขว่าคนละสินค้า → คัดออกก่อนถึง ML
    {"id": "c", "name_th": "หม้อหู จระเข้ #22", "sku": "C", "category_id": "c1"},
    {"id": "d", "name_th": "หม้อหู จระเข้ #28", "sku": "D", "category_id": "c1"},
    # ML เดาว่าซ้ำ
    {"id": "e", "name_th": "ถังปูนสีดำ", "sku": "E", "category_id": "c1"},
    {"id": "f", "name_th": "ถังปูน สีดำ", "sku": "F", "category_id": "c1"},
]
COSINE = {"ab": 0.99, "cd": 0.98, "ef": 0.96}


def _pair_vectors(axis: int, cosine: float, dims: int = 6) -> tuple[list[float], list[float]]:
    first, second = [0.0] * dims, [0.0] * dims
    first[axis] = 1.0
    second[axis] = cosine
    second[axis + 1] = math.sqrt(1 - cosine**2)
    return first, second


VECTORS = [
    *_pair_vectors(0, COSINE["ab"]),
    *_pair_vectors(2, COSINE["cd"]),
    *_pair_vectors(4, COSINE["ef"]),
]


class _Query:
    def __init__(self, data):
        self._data = data

    def select(self, *_):
        return self

    def eq(self, *_):
        return self

    def execute(self):
        return SimpleNamespace(data=self._data)


class _Supabase:
    def table(self, name):
        if name == "taxonomy_nodes":
            return _Query([{"id": "c1", "name_th": "หมวดทดสอบ"}])
        if name == "similarity_matches":
            return _Query([])  # ยังไม่มีคู่ที่คนตัดสิน
        raise AssertionError(f"ตารางที่ไม่คาดไว้: {name}")


def _fake_ml_system():
    def predict(comparisons):
        return ["different" if "แป้ง" in c.product1 else "duplicate" for c in comparisons]

    return SimpleNamespace(
        text_processor=SimpleNamespace(process=lambda name: name),
        model=SimpleNamespace(
            is_trained=True,
            feature_extractor=SimpleNamespace(extract_features=lambda comparisons: comparisons),
            model=SimpleNamespace(
                predict=predict,
                predict_proba=lambda comparisons: [[0.85, 0.15] for _ in comparisons],
            ),
            label_encoder=SimpleNamespace(inverse_transform=lambda labels: labels),
        ),
    )


@pytest.fixture
def scan(monkeypatch):
    monkeypatch.setattr(
        internal_match, "get_taxonomy_service", lambda: SimpleNamespace(supabase=_Supabase())
    )
    monkeypatch.setattr(internal_match, "fetch_all_approved_products", lambda *_: PRODUCTS)
    monkeypatch.setattr(
        internal_match,
        "initialize_embedding_model",
        lambda: SimpleNamespace(encode=lambda names: np.array(VECTORS[: len(names)])),
    )
    monkeypatch.setattr(internal_match, "get_ml_learning_system", _fake_ml_system)

    def run(limit: int = 100) -> dict:
        internal_match.run_scan_task_background("t", threshold=0.90, limit=limit)
        task = internal_match.SCAN_TASKS.pop("t")
        assert task["status"] == "completed", task["error"]
        return task["result"]

    return run


def _pairs(result: dict) -> list[str]:
    return [p["id_a"] + p["id_b"] for p in result["results"]]


def test_pair_the_ml_calls_different_still_reaches_a_person(scan):
    assert "ab" in _pairs(scan())


def test_pairs_the_ml_calls_different_go_after_the_rest(scan):
    """ab คะแนนสูงกว่า ef แต่ ML เดาว่าคนละชิ้น จึงต้องอยู่ท้าย"""
    assert _pairs(scan()) == ["ef", "ab"]


def test_the_limit_keeps_the_pairs_the_ml_thinks_are_duplicates(scan):
    assert _pairs(scan(limit=1)) == ["ef"]


def test_result_says_how_many_pairs_were_held_back_by_the_limit(scan):
    result = scan(limit=1)
    assert result["pairs_found"] == 2
    assert len(result["results"]) == 1


def test_status_endpoint_declares_the_summary_counts(scan):
    """ตัวเลขสรุปต้องอยู่ในโมเดล Pydantic ไม่ใช่ dict เปล่า — ไม่งั้น gen:types ไม่เห็นและ frontend เดาเอง"""
    import asyncio

    internal_match.SCAN_TASKS["t2"] = {
        "status": "completed", "progress": 100, "message": "", "error": None, "result": scan(),
    }
    status = asyncio.run(internal_match.get_internal_scan_status("t2"))
    internal_match.SCAN_TASKS.pop("t2")
    assert status.result.ml_different_count == 1
    assert status.result.results[0].ml_prediction == "similar"


def test_result_counts_every_layer_of_the_queue(scan):
    result = scan()
    assert result["candidates_found"] == 3  # ถึงเกณฑ์คะแนน
    assert result["skipped_resolved"] == 1  # cd — กฎตัวเลขว่าคนละสินค้า
    assert result["ml_different_count"] == 1  # ab
    assert result["pairs_found"] == 2  # ที่เหลือให้คนดู ก่อนตัดเพดาน
