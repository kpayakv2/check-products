"""Backfill price, cost, barcode, unit_name, and metadata.data_warnings on products.

Sources:
1. Legacy 3,103 products (`input/รายการสินค้าพร้อมหมวดหมู่_AI.txt`, UTF-16 + cp874) matched by `sku = itemid`.
2. Import 404 products (`input/new_product/POS_เพิ่มสินค้า_20250727_063658_จากไฟล์สินค้าใหม่.csv`) matched to
   `metadata->>'source' = 'import_wizard'` using `create_standard_name_cleaner()` normalized names.

Dirty values (e.g. cost > price or suspect short/scientific barcodes) are preserved faithfully and flagged in
`metadata.data_warnings` (`cost_exceeds_price`, `barcode_suspect`). Valid non-EAN-13 barcodes such as EAN-8,
12-digit UPC, or clean alphanumeric supplier codes are accepted without warnings.

Usage:
    .venv/Scripts/python.exe scripts/backfill_product_evidence.py --dry-run
    .venv/Scripts/python.exe scripts/backfill_product_evidence.py --apply
    .venv/Scripts/python.exe scripts/backfill_product_evidence.py --revert
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402
from supabase import create_client  # noqa: E402

from src.core.fresh_implementations import ThaiTextProcessor, create_standard_name_cleaner  # noqa: E402

load_dotenv(BASE_DIR / "taxonomy-app" / ".env.local")

DEFAULT_LEGACY_PATH = BASE_DIR / "input" / "รายการสินค้าพร้อมหมวดหมู่_AI.txt"
DEFAULT_IMPORT_CSV_PATH = (
    BASE_DIR / "input" / "new_product" / "POS_เพิ่มสินค้า_20250727_063658_จากไฟล์สินค้าใหม่.csv"
)
DEFAULT_BACKUP_PATH = BASE_DIR / ".scratch" / "ticket01" / "backfill_backup.json"

_SCIENTIFIC_BARCODE_RE = re.compile(r"[eE][+-]\d")
_QTY_UNIT_RE = re.compile(r"([^\d\s.,/+-]+)\s*$")
_PAGE_SIZE = 1000


def _decode_legacy_cell(value: str) -> str:
    try:
        return value.encode("latin1").decode("cp874")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value


def parse_optional_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    text = str(raw).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def clean_barcode(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    cleaned = re.sub(r"\s+", "", str(raw).strip())
    return cleaned or None


def extract_unit_name(qty_str: Any, fallback_unit: Any = None) -> Optional[str]:
    qty = str(qty_str or "").strip()
    if qty:
        match = _QTY_UNIT_RE.search(qty)
        if match:
            unit = match.group(1).strip()
            if unit:
                return unit
    fb = str(fallback_unit or "").strip()
    return fb or None


def compute_data_warnings(
    price: Optional[float],
    cost: Optional[float],
    barcode: Optional[str],
) -> List[str]:
    warnings: List[str] = []
    if cost is not None and price is not None and cost > price:
        warnings.append("cost_exceeds_price")
    if barcode:
        normalized_bc = re.sub(r"\s+", "", barcode.strip())
        if len(normalized_bc) < 5 or _SCIENTIFIC_BARCODE_RE.search(normalized_bc):
            warnings.append("barcode_suspect")
    return warnings


def load_legacy_evidence_rows(path: Path = DEFAULT_LEGACY_PATH) -> List[Dict[str, Any]]:
    lines = path.read_bytes().decode("utf-16").splitlines()
    rows: List[Dict[str, Any]] = []
    for line in lines[1:]:
        fields = _decode_legacy_cell(line).split("\t")
        if len(fields) <= 6:
            continue
        sku = fields[1].strip()
        name = fields[2].strip()
        if not sku or not name:
            continue
        rows.append(
            {
                "sku": sku,
                "name": name,
                "price": parse_optional_float(fields[4]),
                "cost": parse_optional_float(fields[5]),
                "barcode": clean_barcode(fields[6]),
            }
        )
    return rows


def load_import_evidence_rows(path: Path = DEFAULT_IMPORT_CSV_PATH) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.reader(handle))
    if not raw_rows:
        return []
    rows: List[Dict[str, Any]] = []
    for fields in raw_rows[1:]:
        if len(fields) < 10:
            continue
        name = fields[1].strip()
        if not name:
            continue
        rows.append(
            {
                "name": name,
                "price": parse_optional_float(fields[8]),
                "cost": parse_optional_float(fields[7]),
                "barcode": clean_barcode(fields[9]),
                "unit_name": extract_unit_name(fields[3], fields[5]),
            }
        )
    return rows


def _merged_metadata(existing: Any, warnings: List[str]) -> Dict[str, Any]:
    meta = dict(existing) if isinstance(existing, dict) else {}
    if warnings:
        meta["data_warnings"] = warnings
    else:
        meta.pop("data_warnings", None)
    return meta


def build_backfill_plan(
    db_products: List[Dict[str, Any]],
    legacy_rows: List[Dict[str, Any]],
    import_rows: List[Dict[str, Any]],
    processor: Optional[ThaiTextProcessor] = None,
) -> List[Dict[str, Any]]:
    proc = processor or create_standard_name_cleaner()
    legacy_by_sku = {r["sku"]: r for r in legacy_rows if r.get("sku")}

    import_by_norm: Dict[str, Dict[str, Any]] = {}
    for row in import_rows:
        norm_name = proc.process(row["name"])
        if norm_name and norm_name not in import_by_norm:
            import_by_norm[norm_name] = row

    plan: List[Dict[str, Any]] = []
    for prod in db_products:
        prod_id = prod["id"]
        sku = (prod.get("sku") or "").strip()
        existing_meta = prod.get("metadata") if isinstance(prod.get("metadata"), dict) else {}

        source_kind: Optional[str] = None
        after: Optional[Dict[str, Any]] = None

        if sku and sku in legacy_by_sku:
            src = legacy_by_sku[sku]
            source_kind = "legacy"
            warnings = compute_data_warnings(src["price"], src["cost"], src["barcode"])
            after = {
                "price": src["price"],
                "cost": src["cost"],
                "barcode": src["barcode"],
                "unit_name": prod.get("unit_name"),
                "metadata": _merged_metadata(existing_meta, warnings),
            }
        elif existing_meta.get("source") == "import_wizard" and prod.get("name_th"):
            norm = proc.process(prod["name_th"])
            src = import_by_norm.get(norm)
            if src is not None:
                source_kind = "import_wizard"
                warnings = compute_data_warnings(src["price"], src["cost"], src["barcode"])
                after = {
                    "price": src["price"],
                    "cost": src["cost"],
                    "barcode": src["barcode"],
                    "unit_name": src["unit_name"],
                    "metadata": _merged_metadata(existing_meta, warnings),
                }

        if after is None or source_kind is None:
            continue

        before = {
            "price": prod.get("price"),
            "cost": prod.get("cost"),
            "barcode": prod.get("barcode"),
            "unit_name": prod.get("unit_name"),
            "metadata": dict(existing_meta),
        }
        if before == after:
            continue

        plan.append(
            {
                "id": prod_id,
                "sku": sku or None,
                "name_th": prod.get("name_th"),
                "source_kind": source_kind,
                "before": before,
                "after": after,
            }
        )

    return plan


def fetch_all_products(supabase, page_size: int = _PAGE_SIZE) -> List[Dict[str, Any]]:
    all_rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        res = (
            supabase.table("products")
            .select("id, sku, name_th, price, cost, barcode, unit_name, metadata")
            .order("id")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        rows = res.data or []
        if not rows:
            break
        all_rows.extend(rows)
        offset += len(rows)
        if len(rows) < page_size:
            break
    return all_rows


def summarize_plan(plan: List[Dict[str, Any]]) -> Dict[str, int]:
    summary = {
        "total_updates": len(plan),
        "legacy_updates": 0,
        "import_updates": 0,
        "cost_exceeds_price": 0,
        "barcode_suspect": 0,
        "with_barcode": 0,
        "with_unit_name": 0,
    }
    for op in plan:
        if op["source_kind"] == "legacy":
            summary["legacy_updates"] += 1
        elif op["source_kind"] == "import_wizard":
            summary["import_updates"] += 1
        after = op["after"]
        if after.get("barcode"):
            summary["with_barcode"] += 1
        if after.get("unit_name"):
            summary["with_unit_name"] += 1
        for warn in after.get("metadata", {}).get("data_warnings", []):
            if warn in summary:
                summary[warn] += 1
    return summary


def apply_backfill_plan(
    supabase,
    plan: List[Dict[str, Any]],
    backup_path: Path = DEFAULT_BACKUP_PATH,
) -> Dict[str, int]:
    if not plan:
        return {"updated": 0}

    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_payload = [
        {"id": op["id"], "before": op["before"]}
        for op in plan
    ]
    backup_path.write_text(json.dumps(backup_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    updated = 0
    for op in plan:
        res = (
            supabase.table("products")
            .update(op["after"])
            .eq("id", op["id"])
            .execute()
        )
        if not (res.data or []):
            raise RuntimeError(f"Update failed or matched 0 rows for product id={op['id']}")
        updated += 1
    return {"updated": updated}


def revert_backfill_backup(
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
            raise RuntimeError(f"Revert failed or matched 0 rows for product id={rec['id']}")
        reverted += 1
    return {"reverted": reverted}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview backfill plan without writing DB (default)")
    mode.add_argument("--apply", action="store_true", help="Write backup and apply backfill to Postgres")
    mode.add_argument("--revert", action="store_true", help="Revert changes using backup file")
    parser.add_argument("--backup", type=Path, default=DEFAULT_BACKUP_PATH)
    args = parser.parse_args()

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not (url and key):
        print("Missing SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY", file=sys.stderr)
        return 1
    supabase = create_client(url, key)

    if args.revert:
        out = revert_backfill_backup(supabase, backup_path=args.backup)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    db_products = fetch_all_products(supabase)
    legacy_rows = load_legacy_evidence_rows()
    import_rows = load_import_evidence_rows()
    plan = build_backfill_plan(db_products, legacy_rows, import_rows)
    summary = summarize_plan(plan)

    if not args.apply:
        print(json.dumps({"mode": "dry-run", **summary}, ensure_ascii=False, indent=2))
        return 0

    applied = apply_backfill_plan(supabase, plan, backup_path=args.backup)
    print(json.dumps({"mode": "apply", **summary, **applied}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
