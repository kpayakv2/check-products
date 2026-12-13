"""ขั้นนำเข้าต้องไม่ให้ ML ทิ้งคู่ที่จับได้คนเดียว

ตั๋ว 02: `/import-dedup` เคย `continue` คู่ที่ ML เดาว่าคนละชิ้น (มั่นใจ > 0.6) คู่นั้นไม่ถึง
`classifyDedupBucket` เลย สินค้าจึงกลายเป็น "ของใหม่" โดยไม่มีคนดู — วัดเมื่อ 11 ต.ค. ได้ 27 รายการ
จาก 404 ที่ ML ตัดสินคนเดียว (กฎเงียบ) เช่น `ชอล์คมด แมลงสาบ ผง ขวด 50 ตรารถถัง` ซึ่งดูเป็นตัวเดียวกับสตอก
ขัดกับนโยบายนำเข้า "กฎตัดสิน หรือไม่ก็ส่งให้คน"
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from src.api.models import ImportDeduplicationRequest
from src.api.routers import internal_match
from src.services.ml_feedback_learning import AutoNewPolicy

STOCK = [{"id": "s1", "name_th": "ชอล์มด/แมลงสาบ(ผง)ขวด50gตรารถถัง", "price": None}]

NEW = "ชอล์คมด แมลงสาบ ผง ขวด 50 ตรารถถัง"


def _ml_saying(label: str, confidence: float):
    return SimpleNamespace(
        model=SimpleNamespace(
            is_trained=True,
            feature_extractor=SimpleNamespace(extract_features=lambda comparisons: comparisons),
            model=SimpleNamespace(
                predict=lambda comparisons: [label for _ in comparisons],
                predict_proba=lambda comparisons: [[confidence, 1 - confidence] for _ in comparisons],
            ),
            label_encoder=SimpleNamespace(
                classes_=["different", "duplicate"], inverse_transform=lambda labels: labels
            ),
            auto_new=AutoNewPolicy.off(),
        ),
    )


@pytest.fixture
def dedup(monkeypatch):
    def fake_encode(texts):
        vecs = []
        for t in texts:
            if "ชอล์มด" in t:
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.916, 0.401])
        return np.array(vecs, dtype=np.float32)

    monkeypatch.setattr(internal_match, "get_supabase_client", lambda: object())
    monkeypatch.setattr(internal_match, "fetch_all_approved_products", lambda *_: STOCK)
    monkeypatch.setattr(
        internal_match,
        "initialize_dedup_embedding_model",
        lambda: SimpleNamespace(encode=fake_encode),
    )

    def run(ml):
        monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: ml)
        request = ImportDeduplicationRequest(products=[NEW], threshold=0.75)
        return asyncio.run(internal_match.deduplicate_imports(request)).results

    return run


def test_pair_the_ml_calls_different_is_still_returned(dedup):
    matches = dedup(_ml_saying("different", 0.9))
    assert [m.old_product_id for m in matches] == ["s1"]


def test_returned_pair_carries_the_ml_guess_for_the_bucket_and_the_label(dedup):
    [match] = dedup(_ml_saying("different", 0.9))
    assert match.ml_prediction == "different"
    assert "90" in match.reason  # ความมั่นใจของ ML ให้คนเห็นบนป้าย


def test_topk_skips_numeric_mismatch_argmax_and_picks_true_match(monkeypatch):
    """ตั๋ว 05: argmax ที่เป็นคนละ SKU (34 cm) ต้องไม่วีโต้คู่จริง (32 cm) ใน top-K"""
    stock = [
        {"id": "s-34", "name_th": "ถาดกลมเลส 34 cm LH-4414 TLH", "price": 120.0},
        {"id": "s-32", "name_th": "ถาดกลมเลส 32 cm LH-4413 TLH", "price": 100.0},
    ]

    def fake_encode(texts):
        vecs = []
        for t in texts:
            if "34" in t:
                vecs.append([0.996, 0.089])
            elif "32" in t and "lh" in t.lower() and "4413" in t:
                vecs.append([0.985, 0.172])
            else:
                vecs.append([1.0, 0.0])
        return np.array(vecs, dtype=np.float32)

    monkeypatch.setattr(internal_match, "get_supabase_client", lambda: object())
    monkeypatch.setattr(internal_match, "fetch_all_approved_products", lambda *_: stock)
    monkeypatch.setattr(
        internal_match,
        "initialize_dedup_embedding_model",
        lambda: SimpleNamespace(encode=fake_encode),
    )
    monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: None)

    req = ImportDeduplicationRequest(products=["ถาดกลมเลส32cm lh 4413 tlh"], threshold=0.75)
    [match] = asyncio.run(internal_match.deduplicate_imports(req)).results
    assert match.old_product_id == "s-32"
    assert match.identity_verdict == "duplicate"


def test_topk_prefers_duplicate_over_higher_scoring_needs_judgment():
    stock_names = ["ถังปูน 15 สี sp รุ่นพิเศษ", "ถังปูน 15 สี sp"]
    scores = np.array([0.96, 0.94], dtype=np.float32)
    picked = internal_match.select_best_import_candidate(
        "ถังปูน 15 สี SP", scores, stock_names, threshold=0.75
    )
    assert picked is not None
    assert picked[0] == 1


def test_topk_falls_back_to_top1_when_all_candidates_are_different():
    stock_names = ["หม้อหู จระเข้ #24", "หม้อหู จระเข้ #28"]
    scores = np.array([0.95, 0.90], dtype=np.float32)
    picked = internal_match.select_best_import_candidate(
        "หม้อหู จระเข้ #22", scores, stock_names, threshold=0.75
    )
    assert picked is not None
    assert picked[0] == 0
