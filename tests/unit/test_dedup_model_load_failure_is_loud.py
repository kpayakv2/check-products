"""ไฟล์โมเดล ML ตรวจซ้ำที่โหลดไม่ขึ้น ต้องบอกเหตุผลถึงคน ไม่ใช่ทำเหมือนยังไม่เคยเทรน

2026-12-12: ตรวจซ้ำแล้วโมเดลจริงใช้งานได้ (สแกนสด fallback_active=false) แต่ยังมีช่องเงียบเหลือ —
ถ้า joblib.load เองพัง (ไฟล์เสีย, sklearn คนละรุ่นจน unpickle ไม่ได้) ContinuousLearningSystem
แค่ log warning แล้วปล่อย load_error=None · /health กับ /learn/status จึงบอกแค่ "ยังไม่ได้เทรน"
และหน้าตรวจซ้ำบอกว่าใช้ระบบสำรองโดยไม่บอกว่าเพราะอะไร
"""
from __future__ import annotations

from types import SimpleNamespace

from src.api.routers import internal_match
from tests.unit.test_dedup_model_gate import _system
from tests.unit.test_scan_queue_no_ml_hiding import scan  # noqa: F401 — pytest fixture


def test_unreadable_model_file_reports_why_instead_of_looking_untrained(tmp_path):
    (tmp_path / "model.joblib").write_bytes(b"not a joblib pickle")

    system_ = _system(tmp_path)

    assert system_.model.is_trained is False
    assert system_.model.load_error
    assert "โหลด" in system_.model.load_error


def test_scan_fallback_warning_says_why_the_model_is_unusable(scan, monkeypatch):  # noqa: F811
    broken = SimpleNamespace(model=SimpleNamespace(is_trained=False, load_error="ไฟล์โมเดลเสีย"))
    monkeypatch.setattr(internal_match, "get_ml_learning_system", lambda: broken)

    result = scan()

    assert result["fallback_active"] is True
    assert any("ไฟล์โมเดลเสีย" in w for w in result["system_warnings"])
