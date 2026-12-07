"""TDD tests for scripts/backfill_product_evidence.py."""
from __future__ import annotations

from types import SimpleNamespace

from scripts import backfill_product_evidence as bpe


def test_compute_data_warnings_flags_cost_and_suspect_barcode():
    # Too short (<5 chars) or Excel scientific notation -> barcode_suspect
    assert bpe.compute_data_warnings(price=57.0, cost=99.0, barcode="6207") == [
        "cost_exceeds_price",
        "barcode_suspect",
    ]
    assert bpe.compute_data_warnings(price=25.0, cost=15.0, barcode="8.85E+12") == [
        "barcode_suspect",
    ]
    # Valid EAN-13, EAN-8, 12-digit UPC, and alphanumeric supplier codes -> no barcode warning
    assert bpe.compute_data_warnings(price=99.0, cost=57.0, barcode="8850969366011") == []
    assert bpe.compute_data_warnings(price=29.0, cost=15.0, barcode="42429357") == []
    assert bpe.compute_data_warnings(price=57.0, cost=30.0, barcode="850969366011") == []
    assert bpe.compute_data_warnings(price=25.0, cost=16.0, barcode="TP-231") == []
    assert bpe.compute_data_warnings(price=25.0, cost=None, barcode=None) == []


def test_extract_unit_name_from_qty_or_fallback():
    assert bpe.extract_unit_name("5 ลัง", "12.0") == "ลัง"
    assert bpe.extract_unit_name("11 ชิ้น", "") == "ชิ้น"
    assert bpe.extract_unit_name("2 โหล", "12.0") == "โหล"
    assert bpe.extract_unit_name("10", "ชิ้น") == "ชิ้น"
    assert bpe.extract_unit_name("", "") is None


def test_build_backfill_plan_legacy_and_import_preserves_metadata_and_dirty_values():
    db_products = [
        {
            "id": "p-leg-1",
            "sku": "HW001",
            "name_th": "คราดมือเสือ 023 NCL",
            "price": None,
            "cost": None,
            "barcode": None,
            "unit_name": None,
            "metadata": {"keep_me": True},
        },
        {
            "id": "p-imp-1",
            "sku": None,
            "name_th": "ไม้แขวนเสื้อ - ลวด 111 หนุมาน STCP",
            "price": None,
            "cost": None,
            "barcode": None,
            "unit_name": None,
            "metadata": {"source": "import_wizard", "import_batch_id": "b1"},
        },
    ]
    legacy_rows = [
        {
            "sku": "HW001",
            "name": "คราดมือเสือ 023 NCL",
            "price": 57.0,
            "cost": 99.0,  # dirty: cost > price, kept as-is + warning
            "barcode": "6207",  # suspect: short code < 5 chars + warning
        }
    ]
    import_rows = [
        {
            "name": "ไม้แขวนเสื้อ - ลวด 111 หนุมาน STCP",
            "price": 79.0,
            "cost": 48.0,
            "barcode": "8859411901435",
            "unit_name": "ลัง",
        }
    ]

    plan = bpe.build_backfill_plan(db_products, legacy_rows, import_rows)
    assert len(plan) == 2

    leg_op = next(op for op in plan if op["id"] == "p-leg-1")
    assert leg_op["after"]["price"] == 57.0
    assert leg_op["after"]["cost"] == 99.0
    assert leg_op["after"]["barcode"] == "6207"
    assert leg_op["after"]["metadata"]["keep_me"] is True
    assert leg_op["after"]["metadata"]["data_warnings"] == ["cost_exceeds_price", "barcode_suspect"]

    imp_op = next(op for op in plan if op["id"] == "p-imp-1")
    assert imp_op["after"]["price"] == 79.0
    assert imp_op["after"]["cost"] == 48.0
    assert imp_op["after"]["barcode"] == "8859411901435"
    assert imp_op["after"]["unit_name"] == "ลัง"
    assert imp_op["after"]["metadata"]["source"] == "import_wizard"
    assert "data_warnings" not in imp_op["after"]["metadata"]


def test_apply_and_revert_backfill_plan(tmp_path):
    store = {
        "p1": {
            "id": "p1",
            "price": None,
            "cost": None,
            "barcode": None,
            "unit_name": None,
            "metadata": {"source": "import_wizard"},
        }
    }

    class _UpdateQuery:
        def __init__(self, payload):
            self._payload = payload
            self._id = None

        def eq(self, _col, val):
            self._id = val
            return self

        def execute(self):
            row = store[self._id]
            row.update(self._payload)
            return SimpleNamespace(data=[{"id": self._id}])

    class _Table:
        def update(self, payload):
            return _UpdateQuery(payload)

    class _Supabase:
        def table(self, name):
            assert name == "products"
            return _Table()

    plan = [
        {
            "id": "p1",
            "before": dict(store["p1"]),
            "after": {
                "price": 79.0,
                "cost": 48.0,
                "barcode": None,
                "unit_name": "ลัง",
                "metadata": {"source": "import_wizard"},
            },
        }
    ]
    backup_path = tmp_path / "backfill_backup.json"
    summary = bpe.apply_backfill_plan(_Supabase(), plan, backup_path=backup_path)
    assert summary["updated"] == 1
    assert store["p1"]["price"] == 79.0
    assert store["p1"]["unit_name"] == "ลัง"
    assert backup_path.exists()

    rev_summary = bpe.revert_backfill_backup(_Supabase(), backup_path=backup_path)
    assert rev_summary["reverted"] == 1
    assert store["p1"]["price"] is None
    assert store["p1"]["unit_name"] is None
