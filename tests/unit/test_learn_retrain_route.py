"""`POST /api/v1/learn/retrain` ทดสอบกับ DB จำลองและไฟล์โมเดลใน tmp_path

ตั๋ว 02: เดิม tests/integration/test_ml_e2e.py ยิง retrain ใส่เซิร์ฟเวอร์จริง 4 ครั้งทุกรอบที่รัน pytest
ทุกครั้งเขียนทับ model_cache/feedback_model.joblib ที่ระบบใช้งานจริง และเพิ่มแถวใน ml_training_history
(วันที่ 11 ต.ค. ขึ้น 16 ครั้งในชั่วโมงเดียว) — ตอนนี้เทสต์นี้ไม่แตะทั้งสองอย่าง
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from src.api.routers import learn
from src.services.ml_feedback_learning import ContinuousLearningSystem

# คู่ที่กฎตัวเลขเงียบ (NEEDS_JUDGMENT) เพื่อให้ผ่านตัวกรองเข้าสู่การเทรน
DUPLICATES = [
    ("แป้งแคร์สีชมพู", "แป้งแคร์ชมพู"),
    ("กล่องฝาปิดใส", "กล่องตะเกียบฝาใส"),
    ("ถังปูนสีดำ sp", "ถังปูนดำ sp"),
]
DIFFERENT = [
    ("กระชอนพลาสติก", "กระชอนสแตนเลส"),
    ("ครีมอาบน้ำสีม่วง", "ครีมอาบน้ำสีชมพู"),
    ("กล่องใสฝาล็อค", "กล่องทึบฝาเกลียว"),
]


class _DeterministicEmbedder:
    def encode(self, texts):
        vecs = []
        for t in texts:
            v = np.zeros(8, dtype=np.float32)
            for idx, ch in enumerate(t):
                v[(ord(ch) + idx) % 8] += 1.0
            if np.linalg.norm(v) == 0:
                v[0] = 1.0
            vecs.append(v)
        return np.vstack(vecs)


def _rows(count_per_class: int) -> list[dict]:
    rows = []
    for n in range(count_per_class):
        da, db = DUPLICATES[n % 3]
        fa, fb = DIFFERENT[n % 3]
        rows.append({
            "id": f"r{len(rows)}",
            "product_a": {"name_th": f"{da} รุ่น {n}"},
            "product_b": {"name_th": f"{db} รุ่น {n}"},
            "is_duplicate": True,
            # ค่าเก่าใน DB ที่ต้องถูกแทนที่ด้วยคะแนนคำนวณสด
            "similarity_score": 0.01,
        })
        rows.append({
            "id": f"r{len(rows)}",
            "product_a": {"name_th": f"{fa} รุ่น {n}"},
            "product_b": {"name_th": f"{fb} รุ่น {n}"},
            "is_duplicate": False,
            "similarity_score": 0.99,
        })
    return rows


class _Query:
    def __init__(self, rows, inserted):
        self._rows, self._inserted = rows, inserted
        self._range = (0, len(rows) - 1)

    def select(self, *_):
        return self

    def eq(self, *_):
        return self

    def range(self, start, end):
        self._range = (start, end)
        return self

    def insert(self, record):
        self._inserted.append(record)
        return self

    def execute(self):
        start, end = self._range
        return SimpleNamespace(data=self._rows[start : end + 1])


class _Supabase:
    def __init__(self, rows):
        self.rows, self.history = rows, []

    def table(self, name):
        if name == "similarity_matches":
            return _Query(self.rows, [])
        if name == "ml_training_history":
            return _Query([], self.history)
        raise AssertionError(f"ตารางที่ไม่คาดไว้: {name}")


@pytest.fixture
def retrain(monkeypatch, tmp_path):
    def run(rows):
        supabase = _Supabase(rows)
        system = ContinuousLearningSystem(
            supabase,
            model_path=str(tmp_path / "model.joblib"),
            embedding_model=_DeterministicEmbedder(),
        )
        monkeypatch.setattr(learn, "get_ml_learning_system", lambda: system)
        return asyncio.run(learn.trigger_ml_retraining()), supabase, tmp_path / "model.joblib"

    return run


def test_retrain_reports_test_accuracy(retrain):
    body, _, _ = retrain(_rows(15))
    assert body["status"] == "success"
    assert 0.0 <= body["data"]["test_accuracy"] <= 1.0


def test_retrain_filters_to_needs_judgment_and_rescores_live(tmp_path):
    rows = _rows(10) + [
        # กฎ DUPLICATE และ DIFFERENT ต้องถูกกรองออกจากการเทรน
        {
            "id": "dup-rule",
            "product_a": {"name_th": "ถังปูน 15 สี sp"},
            "product_b": {"name_th": "ถังปูน 15 สี SP"},
            "is_duplicate": True,
            "similarity_score": 0.95,
        },
        {
            "id": "diff-rule",
            "product_a": {"name_th": "หม้อหู #22"},
            "product_b": {"name_th": "หม้อหู #28"},
            "is_duplicate": False,
            "similarity_score": 0.99,
        },
    ]
    supabase = _Supabase(rows)
    system = ContinuousLearningSystem(
        supabase,
        model_path=str(tmp_path / "model.joblib"),
        embedding_model=_DeterministicEmbedder(),
    )
    comparisons = system._fetch_training_data()
    assert len(comparisons) == 20
    # ต้องคำนวณคะแนนสด ไม่ใช่ค่า 0.01/0.99 เก่าที่เก็บไว้ใน DB
    assert comparisons[0].similarity_score != pytest.approx(0.01, abs=1e-4)


def test_retrain_writes_the_model_where_it_was_told(retrain):
    _, _, model_file = retrain(_rows(15))
    assert model_file.exists()


def test_retrain_records_one_training_history_row(retrain):
    _, supabase, _ = retrain(_rows(15))
    assert len(supabase.history) == 1


def test_too_little_feedback_is_a_400_not_a_silent_success(retrain):
    with pytest.raises(HTTPException) as error:
        retrain(_rows(2))
    assert error.value.status_code == 400


def test_no_integration_test_retrains_the_live_model():
    """กันไม่ให้การยิง retrain ใส่เซิร์ฟเวอร์จริงกลับเข้ามาในชุด integration"""
    from pathlib import Path

    integration = Path(__file__).resolve().parents[1] / "integration"
    offenders = [p.name for p in integration.glob("*.py") if "/learn/retrain\"" in p.read_text(encoding="utf-8")
                 or "/learn/retrain'" in p.read_text(encoding="utf-8")]
    assert offenders == []
