"""TDD tests for scripts/archive_test_import_batch.py."""
from __future__ import annotations

from types import SimpleNamespace

from scripts import archive_test_import_batch as ati


def test_build_archive_plan_filters_strictly_by_source_status_and_cutoff():
    products = [
        {
            "id": "old-pending-cat",
            "name_th": "ของทดลองรอหมวด",
            "status": "pending_review_category",
            "created_at": "2026-08-28T05:00:00Z",
            "metadata": {"source": "import_wizard", "dedup_bucket": "new"},
        },
        {
            "id": "old-pending-dedup",
            "name_th": "ของทดลองรอซ้ำ",
            "status": "pending_review_dedup",
            "created_at": "2026-08-28T05:00:00Z",
            "metadata": {"source": "import_wizard"},
        },
        {
            "id": "old-rejected",
            "name_th": "ของทดลอง rejected เดิม (เก็บไว้เป็นหลักฐาน dedup)",
            "status": "rejected",
            "created_at": "2026-08-28T05:00:00Z",
            "metadata": {"source": "import_wizard"},
        },
        {
            "id": "new-live-import",
            "name_th": "ของจริงหลังเปิดระบบ",
            "status": "pending_review_category",
            "created_at": "2026-12-07T09:00:00Z",
            "metadata": {"source": "import_wizard"},
        },
        {
            "id": "legacy-approved",
            "name_th": "สินค้าเก่า",
            "status": "approved",
            "created_at": "2026-08-26T00:00:00Z",
            "metadata": {"source": "legacy_labelled"},
        },
    ]

    plan = ati.build_archive_plan(products, archived_at="2026-12-07T07:00:00+00:00")
    assert [op["id"] for op in plan] == ["old-pending-cat", "old-pending-dedup"]
    assert plan[0]["after"]["status"] == "rejected"
    assert plan[0]["after"]["metadata"]["source"] == "import_wizard_archived_test"
    assert plan[0]["after"]["metadata"]["original_source"] == "import_wizard"
    assert plan[0]["after"]["metadata"]["archived_reason"] == "test_batch_2026_08_28_retired_before_golive"


def test_apply_and_revert_archive_plan(tmp_path):
    store = {
        "p1": {
            "id": "p1",
            "name_th": "ของทดลอง 1",
            "status": "pending_review_category",
            "created_at": "2026-08-28T05:00:00Z",
            "metadata": {"source": "import_wizard", "dedup_bucket": "new"},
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
            store[self._id].update(self._payload)
            return SimpleNamespace(data=[{"id": self._id}])

    class _Table:
        def update(self, payload):
            return _UpdateQuery(payload)

    class _Supabase:
        def table(self, name):
            assert name == "products"
            return _Table()

    plan = ati.build_archive_plan(list(store.values()), archived_at="2026-12-07T07:00:00+00:00")
    backup_path = tmp_path / "archive_backup.json"

    res = ati.apply_archive_plan(_Supabase(), plan, backup_path=backup_path)
    assert res == {"archived": 1}
    assert store["p1"]["status"] == "rejected"
    assert store["p1"]["metadata"]["source"] == "import_wizard_archived_test"

    rev = ati.revert_archive_backup(_Supabase(), backup_path=backup_path)
    assert rev == {"reverted": 1}
    assert store["p1"]["status"] == "pending_review_category"
    assert store["p1"]["metadata"]["source"] == "import_wizard"
