"""วงเรียนรู้จัดหมวด (มติเจ้าของ 2026-12-10): อนุมัติหมวดเองที่ความมั่นใจ ≥ 0.7 เมื่อพิสูจน์ได้ · เทรนใหม่ทุก 50 ตัวที่คนยืนยัน

- สิทธิ์อนุมัติเองวัดบน test split ของข้อมูลเก่า (595 รายการที่ระบบไม่เคยเห็น) ผ่านเส้นทางจัดหมวดเดียวกับของจริง
  เปิดเมื่อขอบบน 95% ของอัตราผิดในกลุ่มที่มั่นใจ ≥ 0.7 ไม่เกิน 5%
- โมเดลใหม่ใช้แทนตัวเดิมได้เมื่อ top-1 บน test split ไม่ลดลง (กฎข้อ 6) ไม่งั้นใช้ตัวเดิมต่อ
- ข้อมูลเทรนเพิ่มคือสินค้าที่คนยืนยันหมวดเท่านั้น — ไม่เอาของเก่า (มีในไฟล์อยู่แล้ว) ไม่เอาตัวที่เครื่องอนุมัติเอง
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import pytest

from src.services.category_learning import (
    AUTO_APPROVE_MIN_CONFIDENCE,
    CATEGORY_RETRAIN_EVERY,
    AutoApprovePolicy,
    CategoryLearningLoop,
    auto_approve_policy,
    human_confirmed_rows,
    measure_auto_approve,
    should_auto_approve,
)


def _picks(right: int, wrong: int, confidence: float = 0.9):
    return [(confidence, True)] * right + [(confidence, False)] * wrong


# --- กติกาเปิดสิทธิ์ ---------------------------------------------------------

def test_proven_confident_answers_turn_auto_approve_on():
    # ตัวเลขจริงวันที่ 10 ธ.ค.: มั่นใจ ≥ 0.7 มี 489 จาก 595 ผิด 9 → ขอบบน 3.2%
    policy = measure_auto_approve(_picks(480, 9) + _picks(80, 26, confidence=0.4))

    assert policy.enabled is True
    assert (policy.items, policy.wrong) == (489, 9)
    assert policy.upper_bound <= 0.05


def test_too_few_confident_answers_keep_it_off():
    policy = measure_auto_approve(_picks(20, 0))

    assert policy.enabled is False
    assert policy.upper_bound > 0.05


def test_too_many_mistakes_keep_it_off():
    assert measure_auto_approve(_picks(450, 30)).enabled is False


def test_answers_below_the_threshold_are_not_counted():
    policy = measure_auto_approve(_picks(100, 100, confidence=AUTO_APPROVE_MIN_CONFIDENCE - 0.01))

    assert (policy.items, policy.enabled) == (0, False)


def test_a_model_without_a_measured_policy_never_auto_approves():
    old_model = SimpleNamespace(metadata={"n_samples": 2508})

    assert auto_approve_policy(old_model) == AutoApprovePolicy.off()
    assert should_auto_approve(old_model, 0.99, "hybrid") is False
    assert should_auto_approve(None, 0.99, "hybrid") is False


def test_auto_approve_needs_the_policy_the_threshold_and_the_measured_method():
    on = measure_auto_approve(_picks(480, 9))
    model = SimpleNamespace(metadata={"auto_approve": on.__dict__})

    assert should_auto_approve(model, 0.7, "hybrid") is True
    assert should_auto_approve(model, 0.69, "hybrid") is False
    # วัดผลไว้กับ hybrid เท่านั้น วิธีอื่นให้ความมั่นใจคนละสเกล
    assert should_auto_approve(model, 0.95, "keyword") is False


# --- ข้อมูลเทรนจากคน ----------------------------------------------------------

def _row(name, *, status="approved", source="import_wizard", decided_by=None, category="c1"):
    metadata = {"source": source}
    if decided_by:
        metadata["category_decided_by"] = decided_by
    return {"sku": None, "name_th": name, "category_id": category, "status": status, "metadata": metadata}


def test_only_human_confirmed_imports_become_training_data():
    rows = [
        _row("คนยืนยัน"),
        _row("ของเก่า", source="legacy_labelled"),
        _row("เครื่องอนุมัติเอง", decided_by="ml_auto"),
        _row("ยังไม่ยืนยัน", status="pending_review_category"),
        _row("ไม่มีหมวด", category=None),
    ]

    assert [r["name_th"] for r in human_confirmed_rows(rows)] == ["คนยืนยัน"]


# --- ด่านโมเดลใหม่ -------------------------------------------------------------

class _Model:
    """โมเดลปลอม: ตอบตามตาราง (หมวด, ความมั่นใจ) และบันทึกลงไฟล์เป็น JSON"""

    def __init__(self, name: str, answers: Dict[str, Tuple[str, float]]):
        self.name = name
        self.answers = answers
        self.metadata: Dict = {"name": name}

    def save(self, path) -> Path:
        Path(path).write_text(json.dumps(self.metadata, ensure_ascii=False), encoding="utf-8")
        return Path(path)


TEST_SPLIT = [SimpleNamespace(name=f"สินค้า{i}", sub_category="ถูก") for i in range(100)]


def _answers(right: int) -> Dict[str, Tuple[str, float]]:
    return {p.name: ("ถูก" if i < right else "ผิด", 0.95) for i, p in enumerate(TEST_SPLIT)}


def _loop(tmp_path, current: Optional[_Model], candidate: _Model, confirmed: int = 0):
    state = SimpleNamespace(current=current, trained=0, confirmed=confirmed)

    def train():
        state.trained += 1
        return candidate, {"n_samples": 10}

    def classify_with(name: str, model: Optional[_Model]) -> Tuple[Optional[str], float]:
        return model.answers[name] if model else (None, 0.0)

    loop = CategoryLearningLoop(
        train=train,
        classify_with=classify_with,
        test_products=TEST_SPLIT,
        get_current=lambda: state.current,
        set_current=lambda model: setattr(state, "current", model),
        count_human_confirmed=lambda: state.confirmed,
        model_path=tmp_path / "category.joblib",
    )
    return loop, state


def test_a_model_that_answers_no_worse_replaces_the_current_one(tmp_path):
    current = _Model("เดิม", _answers(90))
    (tmp_path / "category.joblib").write_text('{"name": "เดิม"}', encoding="utf-8")
    loop, state = _loop(tmp_path, current, _Model("ใหม่", _answers(90)))

    result = loop.retrain()

    assert result["status"] == "success"
    assert result["test_split"] == {"current": {"top1_correct": 90, "total": 100},
                                    "candidate": {"top1_correct": 90, "total": 100}}
    assert state.current.name == "ใหม่"
    assert json.loads((tmp_path / "category.joblib").read_text(encoding="utf-8"))["name"] == "ใหม่"
    assert json.loads((tmp_path / "category.joblib.bak").read_text(encoding="utf-8"))["name"] == "เดิม"


def test_a_model_that_answers_worse_is_rejected(tmp_path):
    current = _Model("เดิม", _answers(90))
    loop, state = _loop(tmp_path, current, _Model("ใหม่", _answers(89)))

    result = loop.retrain()

    assert result["status"] == "kept_current"
    assert state.current.name == "เดิม"


def test_every_retrain_measures_the_policy_of_the_model_in_use(tmp_path):
    current = _Model("เดิม", _answers(99))
    loop, state = _loop(tmp_path, current, _Model("ใหม่", _answers(50)))

    result = loop.retrain()

    # ตัวเดิมยังใช้อยู่ → สิทธิ์วัดจากตัวเดิมและบันทึกติดไฟล์ไว้
    assert result["auto_approve"] == auto_approve_policy(state.current).__dict__
    assert auto_approve_policy(state.current).items == 100
    saved = json.loads((tmp_path / "category.joblib").read_text(encoding="utf-8"))
    assert saved["auto_approve"]["items"] == 100


# --- เทรนเองทุก 50 ตัว ----------------------------------------------------------

def test_first_check_only_records_where_counting_starts(tmp_path):
    loop, state = _loop(tmp_path, _Model("เดิม", _answers(90)), _Model("ใหม่", _answers(90)), confirmed=7)

    assert loop.retrain_if_due() is None
    assert state.trained == 0
    assert loop.read_state() == 7


def test_retrains_once_enough_humans_confirmed_and_moves_the_counter(tmp_path):
    loop, state = _loop(tmp_path, _Model("เดิม", _answers(90)), _Model("ใหม่", _answers(90)), confirmed=7)
    loop.retrain_if_due()

    state.confirmed = 7 + CATEGORY_RETRAIN_EVERY - 1
    assert loop.retrain_if_due() is None

    state.confirmed = 7 + CATEGORY_RETRAIN_EVERY
    assert loop.retrain_if_due()["status"] == "success"
    assert state.trained == 1
    assert loop.read_state() == 7 + CATEGORY_RETRAIN_EVERY


def test_a_failed_retrain_does_not_move_the_counter(tmp_path):
    loop, state = _loop(tmp_path, _Model("เดิม", _answers(90)), _Model("ใหม่", _answers(90)))
    loop.retrain_if_due()

    def broken():
        raise RuntimeError("DB หลุด")

    loop.train = broken
    state.confirmed = CATEGORY_RETRAIN_EVERY
    with pytest.raises(RuntimeError):
        loop.retrain_if_due()
    assert loop.read_state() == 0
