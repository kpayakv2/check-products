"""`POST /api/v1/learn/retrain` ทดสอบกับ DB จำลองและไฟล์โมเดลใน tmp_path

ตั๋ว 02: เดิม tests/integration/test_ml_e2e.py ยิง retrain ใส่เซิร์ฟเวอร์จริง 4 ครั้งทุกรอบที่รัน pytest
ทุกครั้งเขียนทับ model_cache/feedback_model.joblib ที่ระบบใช้งานจริง และเพิ่มแถวใน ml_training_history
(วันที่ 11 ต.ค. ขึ้น 16 ครั้งในชั่วโมงเดียว) — ตอนนี้เทสต์นี้ไม่แตะทั้งสองอย่าง
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.api.routers import learn
from src.services.ml_feedback_learning import ContinuousLearningSystem

DUPLICATES = [("ถังปูน 15 สี sp", "ถังปูน 15 สี SP"), ("แป้งแคร์สีชมพู", "แป้งแคร์ชมพู"), ("ลับมีด-โค้ง", "ลับมีด โค้ง")]
DIFFERENT = [("หม้อหู #22", "หม้อหู #28"), ("ถาดกลมเลส 32 cm", "ถาดกลมเลส 34 cm"), ("ขวดซอส 7015", "ขวดซอส 7016")]


def _rows(count_per_class: int) -> list[dict]:
    rows = []
    for n in range(count_per_class):
        for (a, b), is_duplicate, score in (
            (DUPLICATES[n % 3], True, 0.97),
            (DIFFERENT[n % 3], False, 0.99),
        ):
            rows.append({
                "id": f"r{len(rows)}",
                "product_a": {"name_th": f"{a} {n}" if not is_duplicate else a},
                "product_b": {"name_th": f"{b} {n + 1}" if not is_duplicate else b},
                "is_duplicate": is_duplicate,
                "similarity_score": score - n * 0.001,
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
        system = ContinuousLearningSystem(supabase, model_path=str(tmp_path / "model.joblib"))
        monkeypatch.setattr(learn, "get_ml_learning_system", lambda: system)
        return asyncio.run(learn.trigger_ml_retraining()), supabase, tmp_path / "model.joblib"

    return run


def test_retrain_reports_test_accuracy(retrain):
    body, _, _ = retrain(_rows(15))
    assert body["status"] == "success"
    assert 0.0 <= body["data"]["test_accuracy"] <= 1.0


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
