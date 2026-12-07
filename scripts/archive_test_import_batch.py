"""Archive the 2026-08-28 test import_wizard pending rows before Go-Live.

Filters strictly to products with:
  - metadata->>'source' = 'import_wizard'
  - status IN ('pending_review_category', 'pending_review_dedup')
  - created_at < '2026-09-01'

Updates them non-destructively (preserving FK references and all reviewed
similarity_matches) to status='rejected' and metadata.source='import_wizard_archived_test'.

Usage:
    .venv/Scripts/python.exe scripts/archive_test_import_batch.py --dry-run
    .venv/Scripts/python.exe scripts/archive_test_import_batch.py --apply
    .venv/Scripts/python.exe scripts/archive_test_import_batch.py --revert
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402
from supabase import create_client  # noqa: E402

load_dotenv(BASE_DIR / "taxonomy-app" / ".env.local")

DEFAULT_BACKUP_PATH = BASE_DIR / ".scratch" / "ticket01" / "archive_test_import_backup.json"
DEFAULT_CUTOFF_ISO = "2026-09-01T00:00:00Z"
ARCHIVED_SOURCE = "import_wizard_archived_test"
ARCHIVED_REASON = "test_batch_2026_08_28_retired_before_golive"
_TARGET_STATUSES = frozenset({"pending_review_category", "pending_review_dedup"})
_PAGE_SIZE = 1000


def build_archive_plan(
    products: List[Dict[str, Any]],
    *,
    cutoff_iso: str = DEFAULT_CUTOFF_ISO,
    archived_at: Optional[str] = None,
) -> List[Dict[str, Any]]:
    ts = archived_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    plan: List[Dict[str, Any]] = []
    for row in products:
        meta = dict(row.get("metadata") or {})
        if meta.get("source") != "import_wizard":
            continue
        if row.get("status") not in _TARGET_STATUSES:
            continue
        created_at = str(row.get("created_at") or "")
        if not created_at or created_at >= cutoff_iso:
            continue

        new_meta = dict(meta)
        new_meta["original_source"] = "import_wizard"
        new_meta["source"] = ARCHIVED_SOURCE
        new_meta["archived_reason"] = ARCHIVED_REASON
        new_meta["archived_at"] = ts

        plan.append(
            {
                "id": row["id"],
                "name_th": row.get("name_th"),
                "before": {
                    "status": row["status"],
                    "metadata": meta,
                },
                "after": {
                    "status": "rejected",
                    "metadata": new_meta,
                },
            }
        )
    return plan


def fetch_candidate_products(supabase, page_size: int = _PAGE_SIZE) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        res = (
            supabase.table("products")
            .select("id, name_th, status, metadata, created_at")
            .eq("metadata->>source", "import_wizard")
            .order("id")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = res.data or []
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < page_size:
            break
    return rows


def apply_archive_plan(
    supabase,
    plan: List[Dict[str, Any]],
    backup_path: Path = DEFAULT_BACKUP_PATH,
) -> Dict[str, int]:
    if not plan:
        return {"archived": 0}

    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_records = [{"id": op["id"], "before": op["before"]} for op in plan]
    backup_path.write_text(json.dumps(backup_records, ensure_ascii=False, indent=2), encoding="utf-8")

    archived = 0
    for op in plan:
        res = (
            supabase.table("products")
            .update(op["after"])
            .eq("id", op["id"])
            .execute()
        )
        if not (res.data or []):
            raise RuntimeError(f"Archive failed for product id={op['id']}")
        archived += 1
    return {"archived": archived}


def revert_archive_backup(
    supabase,
    backup_path: Path = DEFAULT_BACKUP_PATH,
) -> Dict[str, int]:
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    records = json.loads(backup_path.read_text(encoding="utf-8"))
    reverted = 0
    for rec in records:
        res = (
            supabase.table("products")
            .update(rec["before"])
            .eq("id", rec["id"])
            .execute()
        )
        if not (res.data or []):
            raise RuntimeError(f"Revert failed for product id={rec['id']}")
        reverted += 1
    return {"reverted": reverted}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Preview archive count without writing DB (default)")
    action.add_argument("--apply", action="store_true", help="Write backup and archive target rows")
    action.add_argument("--revert", action="store_true", help="Revert archived rows from backup")
    parser.add_argument("--backup", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF_ISO)
    args = parser.parse_args()

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not (url and key):
        print("Missing SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY", file=sys.stderr)
        return 1
    supabase = create_client(url, key)

    if args.revert:
        out = revert_archive_backup(supabase, backup_path=args.backup)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    candidates = fetch_candidate_products(supabase)
    plan = build_archive_plan(candidates, cutoff_iso=args.cutoff)
    summary = {
        "candidates_scanned": len(candidates),
        "target_archive_count": len(plan),
        "cutoff": args.cutoff,
        "backup_path": str(args.backup),
    }

    if not args.apply:
        print(json.dumps({"mode": "dry-run", **summary}, ensure_ascii=False, indent=2))
        return 0

    applied = apply_archive_plan(supabase, plan, backup_path=args.backup)
    print(json.dumps({"mode": "apply", **summary, **applied}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
