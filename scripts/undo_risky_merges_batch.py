"""Undo the 23 risky merged pairs that differ in BOTH valid EAN-13 barcode and selling price.

Also generates `.scratch/ticket01/same_price_11_barcode_diff_review.md` for the 11 pairs that have
different valid EAN-13 barcodes at the same selling price (without modifying them or the 2 pairs
with a missing leading digit '8').

Never writes literal `reviewed=True`: `--apply` sets `reviewed=False` and `--revert` restores
each row's original `prev["reviewed"]` from `.scratch/ticket01/undo_23_merges_backup.json`.

Usage:
    .venv/Scripts/python.exe scripts/undo_risky_merges_batch.py --dry-run
    .venv/Scripts/python.exe scripts/undo_risky_merges_batch.py --apply
    .venv/Scripts/python.exe scripts/undo_risky_merges_batch.py --revert
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402
from supabase import create_client  # noqa: E402

from scripts.backfill_product_evidence import (  # noqa: E402
    clean_barcode,
    load_legacy_evidence_rows,
    parse_optional_float,
)

load_dotenv(BASE_DIR / "taxonomy-app" / ".env.local")

DEFAULT_BACKUP_PATH = BASE_DIR / ".scratch" / "ticket01" / "undo_23_merges_backup.json"
DEFAULT_SAME_PRICE_BACKUP_PATH = BASE_DIR / ".scratch" / "ticket01" / "undo_11_same_price_backup.json"
DEFAULT_SAME_PRICE_REPORT = BASE_DIR / ".scratch" / "ticket01" / "same_price_11_barcode_diff_review.md"
_EAN13_RE = re.compile(r"^\d{13}$")
_PAGE_SIZE = 1000


def is_ean13(barcode: Optional[str]) -> bool:
    if not barcode:
        return False
    return bool(_EAN13_RE.fullmatch(clean_barcode(barcode) or ""))


def classify_merge_candidate(
    barcode_a: Optional[str],
    price_a: Optional[float],
    barcode_b: Optional[str],
    price_b: Optional[float],
) -> str:
    bc_a = clean_barcode(barcode_a)
    bc_b = clean_barcode(barcode_b)
    if not bc_a or not bc_b or bc_a == bc_b:
        return "other"
    if not (is_ean13(bc_a) and is_ean13(bc_b)):
        return "skip_non_ean13"
    if price_a is None or price_b is None:
        return "other"
    if float(price_a) != float(price_b):
        return "undo_diff_ean13_and_price"
    return "same_price_diff_ean13"


def _resolve_evidence(
    prod: Dict[str, Any],
    legacy_by_sku: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Optional[str], Optional[float]]:
    bc = clean_barcode(prod.get("barcode"))
    price = parse_optional_float(prod.get("price"))
    if legacy_by_sku and (bc is None or price is None):
        sku = (prod.get("sku") or "").strip()
        leg = legacy_by_sku.get(sku)
        if leg:
            if bc is None:
                bc = clean_barcode(leg.get("barcode"))
            if price is None:
                price = parse_optional_float(leg.get("price"))
    return bc, price


def build_undo_plan(
    merge_matches: List[Dict[str, Any]],
    products_by_id: Dict[str, Dict[str, Any]],
    legacy_by_sku: Optional[Dict[str, Dict[str, Any]]] = None,
    reverted_at: Optional[str] = None,
    target_mode: str = "risky",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if target_mode not in ("risky", "same-price"):
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    ts = reverted_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    undo_ops: List[Dict[str, Any]] = []
    same_price_rows: List[Dict[str, Any]] = []

    target_kind = "undo_diff_ean13_and_price" if target_mode == "risky" else "same_price_diff_ean13"
    reason = "different_ean13_and_price" if target_mode == "risky" else "different_ean13_same_price_review"

    for match in merge_matches:
        meta = dict(match.get("metadata") or {})
        if meta.get("resolved_action") != "merge":
            continue

        a_id = match["product_a_id"]
        b_id = match["product_b_id"]
        pa = products_by_id.get(a_id)
        pb = products_by_id.get(b_id)
        if not pa or not pb:
            continue

        bc_a, price_a = _resolve_evidence(pa, legacy_by_sku)
        bc_b, price_b = _resolve_evidence(pb, legacy_by_sku)
        kind = classify_merge_candidate(bc_a, price_a, bc_b, price_b)

        if kind == "same_price_diff_ean13":
            same_price_rows.append(
                {
                    "match_id": match["id"],
                    "sku_a": pa.get("sku"),
                    "name_a": pa.get("name_th"),
                    "barcode_a": bc_a,
                    "price_a": price_a,
                    "sku_b": pb.get("sku"),
                    "name_b": pb.get("name_th"),
                    "barcode_b": bc_b,
                    "price_b": price_b,
                }
            )

        if kind != target_kind:
            continue

        removed_id = meta.get("removed_product_id")
        if removed_id not in (a_id, b_id):
            if pa.get("status") == "duplicate" and pb.get("status") != "duplicate":
                removed_id = a_id
            elif pb.get("status") == "duplicate" and pa.get("status") != "duplicate":
                removed_id = b_id
            else:
                continue

        removed_prod = products_by_id[removed_id]
        needs_product_restore = removed_prod.get("status") == "duplicate"
        if target_mode == "risky" and not needs_product_restore:
            continue

        history_entry = {
            "action": "undo_risky_merge" if target_mode == "risky" else "undo_same_price_merge",
            "previous_resolved_action": meta.get("resolved_action"),
            "previous_resolved_at": meta.get("resolved_at"),
            "previous_keep_product_id": meta.get("keep_product_id"),
            "previous_removed_product_id": meta.get("removed_product_id"),
            "previous_reviewed": match.get("reviewed"),
            "reverted_at": ts,
            "reason": reason,
        }
        new_meta = dict(meta)
        history = list(new_meta.get("history") or [])
        history.append(history_entry)
        new_meta["history"] = history
        new_meta["reverted_reason"] = reason
        new_meta["reverted_at"] = ts
        new_meta.pop("resolved_action", None)
        new_meta.pop("keep_product_id", None)
        new_meta.pop("removed_product_id", None)

        undo_ops.append(
            {
                "match_id": match["id"],
                "removed_product_id": removed_id,
                "restore_product": needs_product_restore,
                "sku_a": pa.get("sku"),
                "name_a": pa.get("name_th"),
                "barcode_a": bc_a,
                "price_a": price_a,
                "sku_b": pb.get("sku"),
                "name_b": pb.get("name_th"),
                "barcode_b": bc_b,
                "price_b": price_b,
                "prev_product_status": removed_prod["status"],
                "prev_match": {
                    "is_duplicate": match.get("is_duplicate"),
                    "reviewed": match.get("reviewed"),
                    "metadata": meta,
                },
                "new_metadata": new_meta,
            }
        )

    return undo_ops, same_price_rows


def write_same_price_report(
    same_price_rows: List[Dict[str, Any]],
    report_path: Path = DEFAULT_SAME_PRICE_REPORT,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# รายงานคู่ Merge ที่ EAN-13 ต่างกันแต่ราคาขายเท่ากัน (ต้องตรวจสอบเพิ่มเติม)",
        "",
        f"พบทั้งหมด **{len(same_price_rows)} คู่** ที่บาร์โค้ด EAN-13 13 หลักทั้งสองฝั่งต่างกันแต่ราคาขายเท่ากัน",
        "*(หมายเหตุ: สคริปต์ชุดนี้คืนสถานะเฉพาะ 23 คู่ที่ต่างทั้ง EAN-13 และราคาขายเท่านั้น และไม่แตะต้อง 2 คู่ที่ตกเลข 8)*",
        "",
        "| # | Match ID | SKU A | ชื่อสินค้า A | EAN-13 A | SKU B | ชื่อสินค้า B | EAN-13 B | ราคาขาย |",
        "|---:|---|---|---|---|---|---|---|---:|",
    ]
    for idx, row in enumerate(same_price_rows, 1):
        lines.append(
            f"| {idx} | `{row['match_id']}` | `{row.get('sku_a') or ''}` | {row.get('name_a') or ''} | "
            f"`{row.get('barcode_a') or ''}` | `{row.get('sku_b') or ''}` | {row.get('name_b') or ''} | "
            f"`{row.get('barcode_b') or ''}` | {row.get('price_a')} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_undo_plan(
    supabase,
    undo_ops: List[Dict[str, Any]],
    backup_path: Path = DEFAULT_BACKUP_PATH,
) -> Dict[str, int]:
    if not undo_ops:
        return {"restored_products": 0, "reopened_matches": 0}

    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_records = [
        {
            "match_id": op["match_id"],
            "removed_product_id": op["removed_product_id"],
            "product_restored": op.get("restore_product", True),
            "prev_product_status": op["prev_product_status"],
            "prev_match": op["prev_match"],
        }
        for op in undo_ops
    ]
    backup_path.write_text(json.dumps(backup_records, ensure_ascii=False, indent=2), encoding="utf-8")

    restored_products = 0
    reopened_matches = 0
    for op in undo_ops:
        if op.get("restore_product", True):
            prod_res = (
                supabase.table("products")
                .update({"status": "approved"})
                .eq("id", op["removed_product_id"])
                .execute()
            )
            if not (prod_res.data or []):
                raise RuntimeError(f"Failed restoring product id={op['removed_product_id']}")
            restored_products += 1

        match_res = (
            supabase.table("similarity_matches")
            .update(
                {
                    "is_duplicate": False,
                    "reviewed": False,
                    "metadata": op["new_metadata"],
                }
            )
            .eq("id", op["match_id"])
            .execute()
        )
        if not (match_res.data or []):
            raise RuntimeError(f"Failed reopening similarity_match id={op['match_id']}")
        reopened_matches += 1

    return {"restored_products": restored_products, "reopened_matches": reopened_matches}


def revert_undo_backup(
    supabase,
    backup_path: Path = DEFAULT_BACKUP_PATH,
) -> Dict[str, int]:
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")

    records = json.loads(backup_path.read_text(encoding="utf-8"))
    reverted = 0
    for rec in records:
        prev_match = rec["prev_match"]
        if rec.get("product_restored", True):
            prod_res = (
                supabase.table("products")
                .update({"status": rec["prev_product_status"]})
                .eq("id", rec["removed_product_id"])
                .execute()
            )
            if not (prod_res.data or []):
                raise RuntimeError(f"Failed reverting product id={rec['removed_product_id']}")

        match_res = (
            supabase.table("similarity_matches")
            .update(
                {
                    "is_duplicate": prev_match["is_duplicate"],
                    "reviewed": prev_match["reviewed"],
                    "metadata": prev_match["metadata"],
                }
            )
            .eq("id", rec["match_id"])
            .execute()
        )
        if not (match_res.data or []):
            raise RuntimeError(f"Failed reverting similarity_match id={rec['match_id']}")
        reverted += 1

    return {"reverted": reverted}


def _fetch_merge_matches(supabase, page_size: int = _PAGE_SIZE) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        res = (
            supabase.table("similarity_matches")
            .select("id, product_a_id, product_b_id, is_duplicate, reviewed, metadata")
            .eq("metadata->>resolved_action", "merge")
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


def _fetch_products_map(supabase, page_size: int = _PAGE_SIZE) -> Dict[str, Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    offset = 0
    while True:
        res = (
            supabase.table("products")
            .select("id, sku, name_th, status, price, cost, barcode, metadata")
            .order("id")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        batch = res.data or []
        if not batch:
            break
        for row in batch:
            by_id[row["id"]] = row
        offset += len(batch)
        if len(batch) < page_size:
            break
    return by_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Preview undo batch without writing DB (default)")
    action.add_argument("--apply", action="store_true", help="Write backup, restore products, reopen matches")
    action.add_argument("--revert", action="store_true", help="Revert using saved backup")
    parser.add_argument(
        "--mode",
        choices=["risky", "same-price"],
        default="risky",
        help="Target 'risky' (23 diff-price merges) or 'same-price' (11 same-price diff-EAN13 merges)",
    )
    parser.add_argument("--backup", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=DEFAULT_SAME_PRICE_REPORT)
    args = parser.parse_args()

    backup_path = args.backup or (
        DEFAULT_SAME_PRICE_BACKUP_PATH if args.mode == "same-price" else DEFAULT_BACKUP_PATH
    )

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not (url and key):
        print("Missing SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY", file=sys.stderr)
        return 1
    supabase = create_client(url, key)

    if args.revert:
        out = revert_undo_backup(supabase, backup_path=backup_path)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    merge_matches = _fetch_merge_matches(supabase)
    products_by_id = _fetch_products_map(supabase)
    legacy_by_sku = {r["sku"]: r for r in load_legacy_evidence_rows()}
    undo_ops, same_price_rows = build_undo_plan(
        merge_matches,
        products_by_id,
        legacy_by_sku=legacy_by_sku,
        target_mode=args.mode,
    )
    if args.mode == "risky":
        write_same_price_report(same_price_rows, report_path=args.report)

    summary = {
        "target_mode": args.mode,
        "total_merge_matches": len(merge_matches),
        "target_undo_count": len(undo_ops),
        "same_price_report_count": len(same_price_rows),
        "same_price_report_path": str(args.report),
        "backup_path": str(backup_path),
    }

    if not args.apply:
        print(json.dumps({"mode": "dry-run", **summary}, ensure_ascii=False, indent=2))
        return 0

    applied = apply_undo_plan(supabase, undo_ops, backup_path=backup_path)
    print(json.dumps({"mode": "apply", **summary, **applied}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
