"""`/import-dedup` ต้องบอกผู้เรียกว่ากำลังใช้ระบบสำรองแทนโมเดล ML ตรวจซ้ำ

PR #40 (13 ธ.ค. 2026) ใส่เหตุผลลง `system_warnings` ของ `/scan-internal` แล้ว แต่ `/import-dedup`
คืน `List[ProductMatchResult]` เปล่าๆ ไม่มีที่ใส่ธง · ถ้าโมเดลไม่พร้อม ทุกคู่ได้คะแนนจากความคล้ายของชื่ออย่างเดียว
แต่ Import Wizard ไม่รู้ จึงไม่มีใครเห็นว่า ML ไม่ได้ทำงาน · ตอนนี้ผลถูกห่อเป็น
`{results, fallback_active, system_warnings}` แบบเดียวกับ `/scan-internal`

เหตุขัดข้องของ ML ต้องไม่หลุดถึงผู้เรียก (`str(e)`) — กฎ API Contract ใน AGENTS.md
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routers import internal_match
from src.services.ml_feedback_learning import AutoNewPolicy
from tests.unit.test_scan_queue_no_ml_hiding import scan  # noqa: F401 — pytest fixture

STOCK = [{"id": "s1", "name_th": "กาวตราช้าง", "price": None}]
SECRET = "connection refused at 10.0.0.5 /srv/secret/model.joblib"


def _trained_ml(extract_features=lambda comps: np.zeros((len(comps), 1))):
    return SimpleNamespace(
        model=SimpleNamespace(
            is_trained=True,
            auto_new=AutoNewPolicy.off(),
            feature_extractor=SimpleNamespace(extract_features=extract_features),
            model=SimpleNamespace(
                predict=lambda X: np.zeros(len(X), dtype=int),
                predict_proba=lambda X: np.tile([0.2, 0.8], (len(X), 1)),
            ),
            label_encoder=SimpleNamespace(
                classes_=np.array(["different", "duplicate"]),
                inverse_transform=lambda p: ["duplicate"] * len(p),
            ),
        ),
    )


def _broken_extract(_comps):
    raise RuntimeError(SECRET)


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setattr(internal_match, "get_supabase_client", lambda: object())
    monkeypatch.setattr(internal_match, "fetch_all_approved_products", lambda *_: STOCK)
    monkeypatch.setattr(
        internal_match,
        "initialize_dedup_embedding_model",
        lambda: SimpleNamespace(encode=lambda texts: np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)),
    )
    app = FastAPI()
    app.include_router(internal_match.router)
    client = TestClient(app)

    def run(ml_system, products=("กาวตราช้าง สีพิเศษ",)):
        monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: ml_system)
        res = client.post(
            "/api/v1/match/import-dedup", json={"products": list(products), "threshold": 0.75}
        )
        assert res.status_code == 200, res.text
        return res.json()

    return run


def test_untrained_model_sets_fallback_flag_and_warns(post):
    body = post(SimpleNamespace(model=SimpleNamespace(is_trained=False, load_error=None)))

    assert body["fallback_active"] is True
    assert body["system_warnings"], "ต้องมีคำเตือนให้คนเห็น"
    assert len(body["results"]) == 1  # ยังได้คู่จากระบบสำรอง ไม่ใช่ผลว่าง


def test_fallback_warning_says_why_the_model_is_unusable(post):
    body = post(SimpleNamespace(model=SimpleNamespace(is_trained=False, load_error="ไฟล์โมเดลเสีย")))

    assert body["fallback_active"] is True
    assert any("ไฟล์โมเดลเสีย" in w for w in body["system_warnings"])


def test_no_ml_system_at_all_is_also_a_fallback(post):
    body = post(None)

    assert body["fallback_active"] is True
    assert body["system_warnings"]


def test_ml_crash_falls_back_without_leaking_the_exception_text(post):
    body = post(_trained_ml(extract_features=_broken_extract))

    assert body["fallback_active"] is True
    assert body["system_warnings"]
    assert all(SECRET not in w and "RuntimeError" not in w for w in body["system_warnings"])
    assert len(body["results"]) == 1


def test_ready_model_is_not_a_fallback(post):
    body = post(_trained_ml())

    assert body["fallback_active"] is False
    assert body["system_warnings"] == []
    [match] = body["results"]
    assert match["mlPrediction"] == "similar"


def test_empty_input_returns_the_same_envelope(post):
    body = post(_trained_ml(), products=())

    assert body == {"results": [], "fallback_active": False, "system_warnings": []}


def test_scan_internal_ml_crash_does_not_leak_the_exception_text(scan, monkeypatch):  # noqa: F811
    monkeypatch.setattr(
        internal_match, "get_ml_learning_system", lambda: _trained_ml(extract_features=_broken_extract)
    )

    result = scan()

    assert result["fallback_active"] is True
    assert result["system_warnings"]
    assert all(SECRET not in w and "RuntimeError" not in w for w in result["system_warnings"])
