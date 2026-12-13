"""ขั้นตรวจของซ้ำตอนนำเข้า: กฎอ่านตัวเลขต้องเห็นสองฝั่งผ่านตัวทำความสะอาดเดียวกัน

ชื่อนำเข้ามาถึง `/import-dedup` หลังผ่าน `/clean` แล้ว (`25x17cm 5114`) แต่ชื่อในสตอกเป็นข้อความดิบ
(`25*17CM #5114`) ถ้าส่งดิบเทียบกับล้างแล้ว `_collapse` จะได้ `2517cm` กับ `25x17cm` ซึ่งไม่เท่ากัน
คู่ที่เป็นของชิ้นเดียวกันจึงตกไปเป็น "ต้องใช้วิจารณญาณ" แทน "สินค้าซ้ำ"
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from src.api.models import ImportDeduplicationRequest
from src.api.routers import internal_match

STOCK_NAME = "กระจกด้ามจับ 25*17CM #5114 IMM"
CLEANED_INPUT = "กระจกด้ามจับ 25x17cm 5114 imm"  # สิ่งที่ /clean คืนให้ wizard


@pytest.fixture
def run_dedup(monkeypatch):
    def run(stock_name: str, input_name: str, ml_system=None):
        stock = [{"id": "s1", "name_th": stock_name, "price": None}]
        monkeypatch.setattr(internal_match, "get_supabase_client", lambda: object())
        monkeypatch.setattr(internal_match, "fetch_all_approved_products", lambda *_: stock)
        monkeypatch.setattr(
            internal_match,
            "initialize_dedup_embedding_model",
            lambda: SimpleNamespace(encode=lambda texts: np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)),
        )
        monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: ml_system)
        req = ImportDeduplicationRequest(products=[input_name], threshold=0.75)
        return asyncio.run(internal_match.deduplicate_imports(req)).results

    return run


def test_same_product_with_size_written_differently_is_a_duplicate(run_dedup):
    [match] = run_dedup(STOCK_NAME, CLEANED_INPUT)
    assert match.identity_verdict == "duplicate"


def test_ratio_written_with_colon_is_a_duplicate(run_dedup):
    [match] = run_dedup("รถเก๋งบังคับวิทยุกล่อง 1:16 (MTY)", "รถเก๋งบังคับวิทยุกล่อง 1:16 mty")
    assert match.identity_verdict == "duplicate"


def test_different_size_is_still_different(run_dedup):
    [match] = run_dedup(STOCK_NAME, "กระจกด้ามจับ 25x18cm 5114 imm")
    assert match.identity_verdict == "different"


def test_names_shown_to_the_reviewer_stay_as_given(run_dedup):
    """คนตรวจต้องเห็นชื่อสตอกตามที่บันทึกไว้ ไม่ใช่ชื่อที่ล้างแล้ว"""
    [match] = run_dedup(STOCK_NAME, CLEANED_INPUT)
    assert match.old_product == STOCK_NAME
    assert match.new_product == CLEANED_INPUT


RAW_INPUT = "กระจกด้ามจับ 25 * 17 CM #5114 IMM"  # ชื่อตามไฟล์ที่ wizard ส่งมา


def test_raw_input_is_cleaned_here_and_matches_like_cleaned_input(run_dedup):
    """wizard ส่งชื่อตามไฟล์มาตรงๆ ได้ เพราะ endpoint ล้างด้วยตัวเดียวกับ /clean เอง"""
    [match] = run_dedup(STOCK_NAME, RAW_INPUT)
    assert match.identity_verdict == "duplicate"
    assert match.new_product == RAW_INPUT


def test_ml_sees_the_name_as_given_like_in_training(monkeypatch, run_dedup):
    """ML เทรนจากชื่อดิบทั้งสองฝั่ง (ml_feedback_learning._fetch_training_data)
    ส่งชื่อที่ล้างแล้วให้มัน = ป้อนข้อมูลคนละแบบกับที่วัดผลไว้"""
    seen = []

    def extract(comparisons):
        seen.extend(comparisons)
        return np.zeros((len(comparisons), 1))

    model = SimpleNamespace(
        is_trained=True,
        feature_extractor=SimpleNamespace(extract_features=extract),
        model=SimpleNamespace(
            predict=lambda X: np.zeros(len(X), dtype=int),
            predict_proba=lambda X: np.tile([0.9, 0.1], (len(X), 1)),
        ),
        label_encoder=SimpleNamespace(inverse_transform=lambda p: ["different"] * len(p)),
    )
    run_dedup(STOCK_NAME, RAW_INPUT, ml_system=SimpleNamespace(model=model))
    assert [(c.product1, c.product2) for c in seen] == [(RAW_INPUT, STOCK_NAME)]
