"""โมเดล ML ตรวจซ้ำต้องโหลดได้หรือบอกตรงๆ ว่าใช้ไม่ได้ และเทรนใหม่ต้องผ่านด่านก่อนใช้

2026-12-10: ไฟล์โมเดลจาก 7 ธ.ค. เก็บ FeatureExtractor ทั้งก้อน พอโค้ด 9 ธ.ค. เปลี่ยนวิธีคำนวณฟีเจอร์
ไฟล์เก่าก็พังด้วย AttributeError ทุกครั้งที่ใช้ และ /import-dedup กลืน error เงียบ
ด่านเทรนใหม่: วัดกับชุดทดสอบตายตัวที่ไม่เคยใช้เทรน ห้ามทายว่า "ซ้ำ" ผิดมากขึ้น (เจ้าของถือว่าแย่กว่า
เพราะสินค้าใหม่จริงจะไม่ได้เข้า POS) และห้ามตอบถูกน้อยลง
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import joblib

from src.api.dependencies import app_state
from src.api.routers import system
from src.services import ml_feedback_learning
from src.services.ml_feedback_learning import (
    ContinuousLearningSystem,
    FeatureExtractor,
    HoldoutMetrics,
    is_holdout_pair,
    passes_gate,
)
from src.services.human_feedback_system import FeedbackType, ProductComparison
from tests.unit.test_learn_retrain_route import _DeterministicEmbedder, _rows, _Supabase


def _system(tmp_path, rows=None):
    return ContinuousLearningSystem(
        _Supabase(rows or []),
        model_path=str(tmp_path / "model.joblib"),
        embedding_model=_DeterministicEmbedder(),
    )


def _pair(a, b):
    return ProductComparison(id="x", product1=a, product2=b, similarity_score=0.9,
                             confidence_score=0.8, ml_prediction=FeedbackType.SIMILAR)


def test_model_file_from_older_feature_code_is_rejected_instead_of_crashing(tmp_path):
    # ตัวสกัดฟีเจอร์แบบเก่า ไม่มี _word_processor / canonicalizer เหมือนไฟล์ 7 ธ.ค.
    old_extractor = SimpleNamespace(scaler=None, is_fitted=True)
    joblib.dump(
        {"model": object(), "feature_extractor": old_extractor, "label_encoder": object(),
         "model_type": "random_forest", "is_trained": True},
        tmp_path / "model.joblib",
    )
    system_ = _system(tmp_path)
    assert system_.model.is_trained is False
    assert "เวอร์ชัน" in system_.model.load_error


def test_retrained_model_reloads_with_the_current_feature_code(tmp_path):
    assert _system(tmp_path, _rows(30)).retrain_model()["status"] == "success"

    reloaded = _system(tmp_path)
    assert reloaded.model.is_trained is True
    label, _ = reloaded.model.predict_relationship(_pair("แป้งแคร์สีชมพู", "แป้งแคร์ชมพู"))
    assert label in (FeedbackType.DUPLICATE, FeedbackType.DIFFERENT)


def test_holdout_split_ignores_pair_order_and_takes_about_a_fifth():
    pairs = [(f"สินค้า {n}", f"สินค้า {n} ใหม่") for n in range(1000)]
    assert all(is_holdout_pair(a, b) == is_holdout_pair(b, a) for a, b in pairs)
    share = sum(is_holdout_pair(a, b) for a, b in pairs) / len(pairs)
    assert 0.15 < share < 0.25


def test_retrain_never_trains_on_holdout_pairs(tmp_path):
    system_ = _system(tmp_path, _rows(30))
    total = len(system_._fetch_training_data())
    result = system_.retrain_model()
    holdout = result["holdout"]["candidate"]
    assert holdout["pairs"] > 0
    assert result["training_result"]["total_samples"] + holdout["pairs"] == total


def test_gate_accepts_a_first_model():
    assert passes_gate(None, HoldoutMetrics(pairs=10, correct=5, false_duplicate=3, false_different=2))


def test_gate_rejects_more_false_duplicates_even_with_more_correct():
    current = HoldoutMetrics(pairs=10, correct=7, false_duplicate=1, false_different=2)
    candidate = HoldoutMetrics(pairs=10, correct=8, false_duplicate=2, false_different=0)
    assert not passes_gate(current, candidate)


def test_gate_rejects_fewer_correct():
    current = HoldoutMetrics(pairs=10, correct=8, false_duplicate=1, false_different=1)
    candidate = HoldoutMetrics(pairs=10, correct=7, false_duplicate=1, false_different=2)
    assert not passes_gate(current, candidate)


def test_gate_accepts_a_tie():
    same = HoldoutMetrics(pairs=10, correct=8, false_duplicate=1, false_different=1)
    assert passes_gate(same, same)


def test_failed_gate_keeps_the_current_model_file(tmp_path, monkeypatch):
    system_ = _system(tmp_path, _rows(30))
    assert system_.retrain_model()["status"] == "success"
    before = (tmp_path / "model.joblib").read_bytes()

    monkeypatch.setattr(ml_feedback_learning, "passes_gate", lambda current, candidate: False)
    result = system_.retrain_model()
    assert result["status"] == "kept_current"
    assert (tmp_path / "model.joblib").read_bytes() == before


def test_replacing_a_model_keeps_a_backup_of_the_old_file(tmp_path):
    system_ = _system(tmp_path, _rows(30))
    system_.retrain_model()
    first = (tmp_path / "model.joblib").read_bytes()
    system_.retrain_model()
    assert (tmp_path / "model.joblib.bak").read_bytes() == first


def test_health_reports_why_the_dedup_model_is_unusable(monkeypatch):
    broken = SimpleNamespace(model=SimpleNamespace(is_trained=False, load_error="ไฟล์โมเดลเวอร์ชัน 1"))
    monkeypatch.setitem(app_state, "ml_learning_system", broken)
    monkeypatch.setitem(app_state, "start_time", 0.0)
    body = asyncio.run(system.health_check())
    assert body.components["ml_dedup_model"] == "untrained: ไฟล์โมเดลเวอร์ชัน 1"
