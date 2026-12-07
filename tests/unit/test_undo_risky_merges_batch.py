"""TDD tests for scripts/undo_risky_merges_batch.py."""
from __future__ import annotations

from types import SimpleNamespace

from scripts import undo_risky_merges_batch as urm


def test_classify_merge_pair_separates_23_risky_11_same_price_and_non_ean13():
    # 1. Both valid EAN-13, different barcode AND different price -> risky_undo
    assert urm.classify_merge_candidate(
        barcode_a="8850000000001", price_a=29.0,
        barcode_b="8850000000002", price_b=49.0,
    ) == "undo_diff_ean13_and_price"

    # 2. Both valid EAN-13, different barcode, SAME price -> report_same_price_only
    assert urm.classify_merge_candidate(
        barcode_a="8850000000001", price_a=29.0,
        barcode_b="8850000000002", price_b=29.0,
    ) == "same_price_diff_ean13"

    # 3. Missing leading 8 (non-EAN-13) -> skip_non_ean13
    assert urm.classify_merge_candidate(
        barcode_a="850969366011", price_a=10.0,
        barcode_b="8850969366011", price_b=10.0,
    ) == "skip_non_ean13"

    assert urm.classify_merge_candidate(
        barcode_a="850969366011", price_a=10.0,
        barcode_b="8850969366011", price_b=20.0,
    ) == "skip_non_ean13"


def test_apply_and_revert_undo_risky_merges_never_writes_reviewed_true_literal(tmp_path):
    products = {
        "keep-1": {"id": "keep-1", "sku": "A1", "name_th": "สินค้า A", "status": "approved", "price": 29.0, "barcode": "8850000000001"},
        "rem-1": {"id": "rem-1", "sku": "A2", "name_th": "สินค้า B", "status": "duplicate", "price": 49.0, "barcode": "8850000000002"},
        "keep-2": {"id": "keep-2", "sku": "B1", "name_th": "สินค้า C", "status": "approved", "price": 25.0, "barcode": "8850000000003"},
        "rem-2": {"id": "rem-2", "sku": "B2", "name_th": "สินค้า D", "status": "duplicate", "price": 25.0, "barcode": "8850000000004"},
    }
    matches = {
        "m-risky": {
            "id": "m-risky",
            "product_a_id": "rem-1",
            "product_b_id": "keep-1",
            "is_duplicate": True,
            "reviewed": True,
            "metadata": {
                "resolved_action": "merge",
                "resolved_at": "2026-10-11T04:28:22.119Z",
                "keep_product_id": "keep-1",
                "removed_product_id": "rem-1",
            },
        },
        "m-same-price": {
            "id": "m-same-price",
            "product_a_id": "rem-2",
            "product_b_id": "keep-2",
            "is_duplicate": True,
            "reviewed": True,
            "metadata": {
                "resolved_action": "merge",
                "resolved_at": "2026-10-11T04:29:00.000Z",
                "keep_product_id": "keep-2",
                "removed_product_id": "rem-2",
            },
        },
    }

    class _UpdateQuery:
        def __init__(self, table_name, payload):
            self._table = table_name
            self._payload = payload
            self._id = None

        def eq(self, _col, val):
            self._id = val
            return self

        def execute(self):
            target = products if self._table == "products" else matches
            target[self._id].update(self._payload)
            return SimpleNamespace(data=[{"id": self._id}])

    class _Table:
        def __init__(self, name):
            self._name = name

        def update(self, payload):
            return _UpdateQuery(self._name, payload)

    class _Supabase:
        def table(self, name):
            return _Table(name)

    undo_ops, same_price_rows = urm.build_undo_plan(list(matches.values()), products)
    assert len(undo_ops) == 1
    assert undo_ops[0]["match_id"] == "m-risky"
    assert undo_ops[0]["removed_product_id"] == "rem-1"
    assert len(same_price_rows) == 1
    assert same_price_rows[0]["match_id"] == "m-same-price"

    backup_path = tmp_path / "undo_backup.json"
    report_path = tmp_path / "same_price.md"
    urm.write_same_price_report(same_price_rows, report_path)
    assert "สินค้า C" in report_path.read_text(encoding="utf-8")

    res = urm.apply_undo_plan(_Supabase(), undo_ops, backup_path=backup_path)
    assert res["restored_products"] == 1
    assert res["reopened_matches"] == 1
    assert products["rem-1"]["status"] == "approved"
    assert matches["m-risky"]["is_duplicate"] is False
    assert matches["m-risky"]["reviewed"] is False
    assert matches["m-risky"]["metadata"]["reverted_reason"] == "different_ean13_and_price"
    assert len(matches["m-risky"]["metadata"]["history"]) == 1
    # same-price pair must stay untouched
    assert products["rem-2"]["status"] == "duplicate"
    assert matches["m-same-price"]["reviewed"] is True

    rev = urm.revert_undo_backup(_Supabase(), backup_path=backup_path)
    assert rev["reverted"] == 1
    assert products["rem-1"]["status"] == "duplicate"
    assert matches["m-risky"]["is_duplicate"] is True
    assert matches["m-risky"]["reviewed"] is True


def test_same_price_mode_handles_already_approved_product_and_reverts_cleanly(tmp_path):
    products = {
        "keep-1": {"id": "keep-1", "sku": "C1", "name_th": "สินค้า X", "status": "approved", "price": 159.0, "barcode": "6891217151531"},
        "rem-dup": {"id": "rem-dup", "sku": "C2", "name_th": "สินค้า Y", "status": "duplicate", "price": 159.0, "barcode": "6891217152835"},
        "keep-2": {"id": "keep-2", "sku": "D1", "name_th": "สินค้า Z", "status": "approved", "price": 10.0, "barcode": "8858870256056"},
        "rem-app": {"id": "rem-app", "sku": "D2", "name_th": "สินค้า W", "status": "approved", "price": 10.0, "barcode": "8858870251259"},
    }
    matches = {
        "m-sp-dup": {
            "id": "m-sp-dup",
            "product_a_id": "keep-1",
            "product_b_id": "rem-dup",
            "is_duplicate": True,
            "reviewed": True,
            "metadata": {
                "resolved_action": "merge",
                "keep_product_id": "keep-1",
                "removed_product_id": "rem-dup",
            },
        },
        "m-sp-app": {
            "id": "m-sp-app",
            "product_a_id": "keep-2",
            "product_b_id": "rem-app",
            "is_duplicate": True,
            "reviewed": True,
            "metadata": {
                "resolved_action": "merge",
                "keep_product_id": "keep-2",
                "removed_product_id": "rem-app",
            },
        },
    }

    class _UpdateQuery:
        def __init__(self, table_name, payload):
            self._table = table_name
            self._payload = payload
            self._id = None

        def eq(self, _col, val):
            self._id = val
            return self

        def execute(self):
            target = products if self._table == "products" else matches
            target[self._id].update(self._payload)
            return SimpleNamespace(data=[{"id": self._id}])

    class _Table:
        def __init__(self, name):
            self._name = name

        def update(self, payload):
            return _UpdateQuery(self._name, payload)

    class _Supabase:
        def table(self, name):
            return _Table(name)

    undo_ops, _ = urm.build_undo_plan(list(matches.values()), products, target_mode="same-price")
    assert len(undo_ops) == 2

    backup_path = tmp_path / "undo_sp.json"
    res = urm.apply_undo_plan(_Supabase(), undo_ops, backup_path=backup_path)
    assert res == {"restored_products": 1, "reopened_matches": 2}
    assert products["rem-dup"]["status"] == "approved"
    assert products["rem-app"]["status"] == "approved"
    assert matches["m-sp-dup"]["reviewed"] is False
    assert matches["m-sp-app"]["reviewed"] is False
    assert matches["m-sp-dup"]["metadata"]["reverted_reason"] == "different_ean13_same_price_review"
    assert matches["m-sp-app"]["metadata"]["reverted_reason"] == "different_ean13_same_price_review"

    rev = urm.revert_undo_backup(_Supabase(), backup_path=backup_path)
    assert rev == {"reverted": 2}
    assert products["rem-dup"]["status"] == "duplicate"
    assert products["rem-app"]["status"] == "approved"
    assert matches["m-sp-dup"]["reviewed"] is True
    assert matches["m-sp-app"]["reviewed"] is True
