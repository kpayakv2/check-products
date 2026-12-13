"""`fallback_active` ของ `/scan-internal` ต้องหมายถึง "โมเดล ML ใช้ไม่ได้" เท่านั้น

เจอ 13 ธ.ค. 2026 (รอบสิบสอง): `else` ก้อนเดียวรับทั้งกรณีโมเดลไม่พร้อม และกรณีโมเดลพร้อมแต่ไม่มีคู่ให้ประเมิน
(ไม่มีคู่ถึงเกณฑ์ หรือทุกคู่ถูกคน/กฎตัดสินไปแล้ว) สแกนที่ไม่เจออะไรจึงตอบ `fallback_active=true`
และหน้าตรวจซ้ำขึ้นกล่อง "ระบบ AI ไม่พร้อมใช้งาน" ทั้งที่โมเดลทำงานปกติ
ความหมายเดียวกับ `/import-dedup` (ดู test_import_dedup_fallback_flag.py)
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.api.routers import internal_match
from tests.unit.test_scan_queue_no_ml_hiding import PRODUCTS, scan  # noqa: F401 — pytest fixture


def _orthogonal_vectors(monkeypatch):
    """ทุกสินค้าอยู่คนละแกน — ไม่มีคู่ไหนถึงเกณฑ์ 0.90"""
    monkeypatch.setattr(
        internal_match,
        "initialize_dedup_embedding_model",
        lambda: SimpleNamespace(encode=lambda names: np.eye(len(PRODUCTS))[: len(names)]),
    )


def test_ready_model_with_no_pairs_is_not_a_fallback(scan, monkeypatch):  # noqa: F811
    _orthogonal_vectors(monkeypatch)

    result = scan()

    assert result["pairs_found"] == 0
    assert result["fallback_active"] is False
    assert result["system_warnings"] == []


def test_ready_model_when_every_pair_is_already_resolved_is_not_a_fallback(scan, monkeypatch):  # noqa: F811
    monkeypatch.setattr(internal_match, "is_pair_resolved", lambda *_: True)

    result = scan()

    assert result["candidates_found"] > 0
    assert result["skipped_resolved"] == result["candidates_found"]
    assert result["fallback_active"] is False
    assert result["system_warnings"] == []


def test_unusable_model_with_no_pairs_is_still_reported(scan, monkeypatch):  # noqa: F811
    """ธงบอกสถานะโมเดล ไม่ใช่ว่ามีคู่ให้ประเมินหรือไม่ — โมเดลเสียต้องบอกเสมอ"""
    _orthogonal_vectors(monkeypatch)
    broken = SimpleNamespace(model=SimpleNamespace(is_trained=False, load_error="ไฟล์โมเดลเสีย"))
    monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: broken)

    result = scan()

    assert result["fallback_active"] is True
    assert any("ไฟล์โมเดลเสีย" in w for w in result["system_warnings"])


def test_unusable_model_with_pairs_is_still_reported(scan, monkeypatch):  # noqa: F811
    monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: None)

    result = scan()

    assert result["pairs_found"] > 0
    assert result["fallback_active"] is True
    assert result["system_warnings"]
