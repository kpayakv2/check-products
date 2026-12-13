"""ให้ ML ตัดสิน "ไม่ซ้ำ → ของใหม่" เองได้ ต่อเมื่อพิสูจน์บนชุดทดสอบแล้วว่าผิดไม่เกิน 5% (มติเจ้าของ 2026-12-10)

ทิศเดียวเท่านั้น: คู่ที่ ML คิดว่าซ้ำไปถึงคนเสมอ · วัดเฉพาะคู่ในโซนรีวิว (คะแนน 0.80–0.95)
เพราะเป็นกลุ่มที่เครื่องจะตัดสินจริง · เกณฑ์คือขอบบน 95% ของอัตราผิด ไม่ใช่อัตราผิดที่เห็น
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import joblib
import numpy as np

from src.api.models import ImportDeduplicationRequest
from src.api.routers import internal_match
from src.services.ml_feedback_learning import AutoNewPolicy, measure_auto_new
from tests.unit.test_dedup_model_gate import _system
from tests.unit.test_learn_retrain_route import _rows


def _measure(n_right, n_wrong, proba=0.95, score=0.9):
    total = n_right + n_wrong
    return measure_auto_new(
        [proba] * total,
        [score] * total,
        ["different"] * n_right + ["duplicate"] * n_wrong,
    )


def test_enough_error_free_pairs_turn_it_on():
    policy = _measure(59, 0)
    assert policy.enabled is True
    assert policy.upper_bound <= 0.05


def test_a_handful_of_error_free_pairs_is_not_proof():
    policy = _measure(9, 0)
    assert policy.enabled is False
    assert policy.pairs == 9 and policy.wrong == 0


def test_one_wrong_call_needs_more_evidence():
    assert _measure(59, 1).enabled is False


def test_pairs_outside_the_review_band_or_below_confidence_do_not_count():
    policy = measure_auto_new(
        [0.95, 0.95, 0.5, 0.95],
        [0.70, 0.97, 0.90, 0.90],
        ["different", "different", "duplicate", "different"],
    )
    assert policy.pairs == 1 and policy.wrong == 0


def test_no_qualifying_pairs_means_off():
    assert measure_auto_new([], [], []).enabled is False


def test_policy_is_saved_with_the_model_and_old_files_default_to_off(tmp_path):
    system_ = _system(tmp_path, _rows(30))
    result = system_.retrain_model()
    assert result["status"] == "success"
    assert "auto_new" in result

    system_.model.auto_new = AutoNewPolicy(min_proba=0.9, pairs=80, wrong=0, upper_bound=0.037, enabled=True)
    system_.model.save_model(system_.model_path)
    assert _system(tmp_path).model.auto_new.enabled is True

    data = joblib.load(system_.model_path)
    data.pop("auto_new")
    joblib.dump(data, system_.model_path)
    assert _system(tmp_path).model.auto_new.enabled is False


def _run_import_dedup(monkeypatch, policy, p_different):
    stock = [{"id": "s1", "name_th": "กาวตราช้าง", "price": None}]
    monkeypatch.setattr(internal_match, "get_supabase_client", lambda: object())
    monkeypatch.setattr(internal_match, "fetch_all_approved_products", lambda *_: stock)
    monkeypatch.setattr(
        internal_match,
        "initialize_dedup_embedding_model",
        lambda: SimpleNamespace(encode=lambda texts: np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)),
    )
    model = SimpleNamespace(
        is_trained=True,
        auto_new=policy,
        feature_extractor=SimpleNamespace(extract_features=lambda comps: np.zeros((len(comps), 1))),
        model=SimpleNamespace(
            predict=lambda X: np.zeros(len(X), dtype=int),
            predict_proba=lambda X: np.tile([p_different, 1 - p_different], (len(X), 1)),
            classes_=np.array([0, 1]),
        ),
        label_encoder=SimpleNamespace(
            classes_=np.array(["different", "duplicate"]),
            inverse_transform=lambda p: ["different"] * len(p),
        ),
    )
    monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: SimpleNamespace(model=model))
    req = ImportDeduplicationRequest(products=["กาวตราช้าง สีพิเศษ"], threshold=0.75)
    [match] = asyncio.run(internal_match.deduplicate_imports(req)).results
    return match


ON = AutoNewPolicy(min_proba=0.9, pairs=80, wrong=0, upper_bound=0.037, enabled=True)
OFF = AutoNewPolicy(min_proba=0.9, pairs=9, wrong=0, upper_bound=0.28, enabled=False)


def test_import_dedup_allows_auto_new_only_when_proven_and_confident(monkeypatch):
    assert _run_import_dedup(monkeypatch, ON, 0.95).ml_auto_new is True
    assert _run_import_dedup(monkeypatch, ON, 0.85).ml_auto_new is False
    assert _run_import_dedup(monkeypatch, OFF, 0.99).ml_auto_new is False


def test_import_dedup_reports_how_sure_ml_is_that_they_differ(monkeypatch):
    assert _run_import_dedup(monkeypatch, ON, 0.95).ml_different_probability == 0.95
