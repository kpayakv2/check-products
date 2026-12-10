"""เทรน ML ตรวจซ้ำใหม่อัตโนมัติเมื่อคนตรวจคู่ใหม่ครบ 20 คู่ (มติเจ้าของ 2026-12-10)

ตัวนับเก็บในไฟล์ข้างโมเดล ผลไม่ผ่านด่านก็ต้องเลื่อนตัวนับ ไม่งั้นจะเทรนซ้ำทุกรอบที่เช็ก
"""
from __future__ import annotations

import pytest

from src.services.ml_feedback_learning import AUTO_RETRAIN_EVERY, ContinuousLearningSystem


@pytest.fixture
def system(tmp_path, monkeypatch):
    s = ContinuousLearningSystem(None, model_path=str(tmp_path / "model.joblib"))
    s.retrain_calls = 0

    def fake_retrain():
        s.retrain_calls += 1
        return {"status": s.next_status}

    s.next_status = "success"
    monkeypatch.setattr(s, "retrain_model", fake_retrain)
    s.reviewed = 0
    monkeypatch.setattr(s, "count_reviewed_pairs", lambda: s.reviewed)
    return s


def test_does_not_retrain_before_enough_new_verdicts(system):
    system._write_retrain_state(100)
    system.reviewed = 100 + AUTO_RETRAIN_EVERY - 1
    assert system.retrain_if_due() is None
    assert system.retrain_calls == 0


def test_retrains_once_enough_new_verdicts_arrive(system):
    system._write_retrain_state(100)
    system.reviewed = 100 + AUTO_RETRAIN_EVERY
    assert system.retrain_if_due()["status"] == "success"
    assert system._read_retrain_state() == 100 + AUTO_RETRAIN_EVERY


def test_a_rejected_candidate_still_moves_the_counter(system):
    system._write_retrain_state(100)
    system.reviewed = 130
    system.next_status = "kept_current"
    system.retrain_if_due()
    assert system.retrain_if_due() is None
    assert system.retrain_calls == 1


def test_an_error_retries_on_the_next_check(system):
    system._write_retrain_state(100)
    system.reviewed = 130
    system.next_status = "error"
    system.retrain_if_due()
    assert system._read_retrain_state() == 100


def test_first_check_with_a_working_model_only_starts_counting(system):
    system.model.is_trained = True
    system.reviewed = 500
    assert system.retrain_if_due() is None
    assert system._read_retrain_state() == 500


def test_first_check_without_a_working_model_trains_now(system):
    system.reviewed = 500
    system.retrain_if_due()
    assert system.retrain_calls == 1
