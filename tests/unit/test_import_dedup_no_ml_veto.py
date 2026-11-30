"""ขั้นนำเข้าต้องไม่ให้ ML ทิ้งคู่ที่จับได้คนเดียว

ตั๋ว 02: `/import-dedup` เคย `continue` คู่ที่ ML เดาว่าคนละชิ้น (มั่นใจ > 0.6) คู่นั้นไม่ถึง
`classifyDedupBucket` เลย สินค้าจึงกลายเป็น "ของใหม่" โดยไม่มีคนดู — วัดเมื่อ 11 ต.ค. ได้ 27 รายการ
จาก 404 ที่ ML ตัดสินคนเดียว (กฎเงียบ) เช่น `ชอล์คมด แมลงสาบ ผง ขวด 50 ตรารถถัง` ซึ่งดูเป็นตัวเดียวกับสตอก
ขัดกับนโยบายนำเข้า "กฎตัดสิน หรือไม่ก็ส่งให้คน"
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from src.api.models import ImportDeduplicationRequest
from src.api.routers import internal_match

STOCK = [{"id": "s1", "name_th": "ชอล์มด/แมลงสาบ(ผง)ขวด50gตรารถถัง", "embedding": [1.0, 0.0], "price": None}]
NEW = "ชอล์คมด แมลงสาบ ผง ขวด 50 ตรารถถัง"


def _ml_saying(label: str, confidence: float):
    return SimpleNamespace(
        text_processor=SimpleNamespace(process=lambda name: name),
        model=SimpleNamespace(
            is_trained=True,
            feature_extractor=SimpleNamespace(extract_features=lambda comparisons: comparisons),
            model=SimpleNamespace(
                predict=lambda comparisons: [label for _ in comparisons],
                predict_proba=lambda comparisons: [[confidence, 1 - confidence] for _ in comparisons],
            ),
            label_encoder=SimpleNamespace(inverse_transform=lambda labels: labels),
        ),
    )


@pytest.fixture
def dedup(monkeypatch):
    monkeypatch.setattr(internal_match, "get_supabase_client", lambda: object())
    monkeypatch.setattr(internal_match, "fetch_all_approved_products", lambda *_: STOCK)
    monkeypatch.setattr(
        internal_match,
        "initialize_embedding_model",
        lambda: SimpleNamespace(encode=lambda names: [[0.916, 0.401] for _ in names]),
    )

    def run(ml):
        monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: ml)
        request = ImportDeduplicationRequest(products=[NEW], threshold=0.75)
        return asyncio.run(internal_match.deduplicate_imports(request))

    return run


def test_pair_the_ml_calls_different_is_still_returned(dedup):
    matches = dedup(_ml_saying("different", 0.9))
    assert [m.old_product_id for m in matches] == ["s1"]


def test_returned_pair_carries_the_ml_guess_for_the_bucket_and_the_label(dedup):
    [match] = dedup(_ml_saying("different", 0.9))
    assert match.ml_prediction == "different"
    assert "90" in match.reason  # ความมั่นใจของ ML ให้คนเห็นบนป้าย
