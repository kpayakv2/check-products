"""เคลียร์ 31 คู่สินค้าที่ซ้ำซ้อนใน similarity_matches ตาม ADR 0003 และ Ticket 03

สำหรับ 31 คู่สินค้าที่มี 2 แถวในตาราง:
- แถวหนึ่งเป็นแถว cosine ที่คนตัดสินแล้ว (reviewed=true)
- อีกแถวหนึ่งเป็นแถว legacy_embedding_scan ที่ยังค้างไม่ตรวจ (reviewed=false)

การดำเนินการตามคำตัดสิน Q5:
- เก็บแถวสแกนเดิม (legacy_embedding_scan) ไว้ เพื่อรักษา id ที่ fixture v2 และระบบเดิมอ้างอิง
- ย้ายคำตัดสินของคน (is_duplicate, reviewed, reviewed_at, metadata) ลงในแถวสแกน
- บันทึก live_similarity_score จากแถว cosine
- ลบแถว cosine
- สำรองข้อมูลแถวที่ลบและสถานะก่อนหน้าไว้ใน .scratch/consolidated_pairs_backup.json เพื่อให้สามารถ --revert ได้

การใช้งาน:
    .venv/Scripts/python.exe scripts/resolve_duplicate_pairs.py           # Dry-run แสดงผลโดยไม่เขียน DB
    .venv/Scripts/python.exe scripts/resolve_duplicate_pairs.py --apply   # บันทึกจริงและสร้างไฟล์สำรอง
    .venv/Scripts/python.exe scripts/resolve_duplicate_pairs.py --revert  # กู้คืนกลับสู่สถานะเดิม
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402
from supabase import create_client  # noqa: E402

load_dotenv(BASE_DIR / "taxonomy-app" / ".env.local")

BACKUP_FILE = BASE_DIR / ".scratch" / "consolidated_pairs_backup.json"
FETCH_PAGE_SIZE = 1000


@dataclass
class ConsolidationPlan:
    updates: List[Dict[str, Any]] = field(default_factory=list)
    deletions: List[Dict[str, Any]] = field(default_factory=list)
    skipped_groups: List[Tuple[str, str, str]] = field(default_factory=list)
    backup_data: List[Dict[str, Any]] = field(default_factory=list)


def canonical_pair_key(row: Dict[str, Any]) -> Tuple[str, str]:
    a, b = row["product_a_id"], row["product_b_id"]
    return (a, b) if a < b else (b, a)


def plan_consolidation(rows: List[Dict[str, Any]]) -> ConsolidationPlan:
    """ฟังก์ชันบริสุทธิ์: วางแผนการรวมคู่สินค้าซ้อนโดยไม่แตะต้อง DB"""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("product_a_id") and r.get("product_b_id"):
            groups[canonical_pair_key(r)].append(r)

    plan = ConsolidationPlan()

    for (p1, p2), group in groups.items():
        if len(group) < 2:
            continue

        if len(group) > 2:
            plan.skipped_groups.append((p1, p2, f"มีมากกว่า 2 แถว ({len(group)} แถว)"))
            continue

        # ค้นหาแถว cosine (แถวที่คนตัดสิน) และแถว scan (แถวคิวเดิม)
        cosine_rows = [r for r in group if r.get("algorithm") == "cosine"]
        scan_rows = [r for r in group if r.get("algorithm") != "cosine"]

        if len(cosine_rows) != 1 or len(scan_rows) != 1:
            plan.skipped_groups.append(
                (p1, p2, f"แถวไม่ได้แบ่งเป็น cosine 1 และ scan 1 (cosine={len(cosine_rows)}, scan={len(scan_rows)})")
            )
            continue

        cosine_row = cosine_rows[0]
        scan_row = scan_rows[0]

        # รวม metadata
        scan_meta = dict(scan_row.get("metadata") or {})
        cosine_meta = dict(cosine_row.get("metadata") or {})

        merged_meta = {**scan_meta, **cosine_meta}
        if "similarity_score" in cosine_row:
            merged_meta["live_similarity_score"] = cosine_row["similarity_score"]

        update_payload = {
            "is_duplicate": cosine_row.get("is_duplicate"),
            "reviewed": cosine_row.get("reviewed", True),
            "reviewed_at": cosine_row.get("reviewed_at") or scan_row.get("reviewed_at"),
            "metadata": merged_meta,
        }

        plan.updates.append(
            {
                "target_id": scan_row["id"],
                "pair": (p1, p2),
                "payload": update_payload,
                "original_row": scan_row,
            }
        )

        plan.deletions.append(
            {
                "id": cosine_row["id"],
                "pair": (p1, p2),
                "deleted_row": cosine_row,
            }
        )

        plan.backup_data.append(
            {
                "pair": (p1, p2),
                "scan_row_original": scan_row,
                "cosine_row_deleted": cosine_row,
            }
        )

    return plan


def fetch_all_matches(supabase) -> List[Dict[str, Any]]:
    """ดึงทุกแถวจาก similarity_matches แบบแบ่งหน้าเพื่อหลีกเลี่ยง PostgREST ceiling"""
    rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        res = (
            supabase.table("similarity_matches")
            .select("*")
            .range(offset, offset + FETCH_PAGE_SIZE - 1)
            .execute()
        )
        batch = res.data or []
        rows.extend(batch)
        if len(batch) < FETCH_PAGE_SIZE:
            break
        offset += FETCH_PAGE_SIZE
    return rows


def execute_apply(supabase, plan: ConsolidationPlan, backup_path: Path):
    """ดำเนินการอัปเดตและลบใน DB พร้อมบันทึกไฟล์สำรอง"""
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(plan.backup_data, f, ensure_ascii=False, indent=2)
    print(f"[SUCCESS] บันทึกไฟล์สำรอง: {backup_path} ({len(plan.backup_data)} รายการ)")

    # 1. Update scan rows
    for item in plan.updates:
        target_id = item["target_id"]
        payload = item["payload"]
        supabase.table("similarity_matches").update(payload).eq("id", target_id).execute()
    print(f"[SUCCESS] อัปเดตแถวสแกนเรียบร้อย: {len(plan.updates)} แถว")

    # 2. Delete cosine rows
    delete_ids = [d["id"] for d in plan.deletions]
    for del_id in delete_ids:
        supabase.table("similarity_matches").delete().eq("id", del_id).execute()
    print(f"[SUCCESS] ลบแถว cosine ที่ซ้อนเรียบร้อย: {len(delete_ids)} แถว")


def execute_revert(supabase, backup_path: Path):
    """ย้อนการทำงานโดยอ่านจากไฟล์สำรอง"""
    if not backup_path.exists():
        print(f"[ERROR] ไม่พบไฟล์สำรอง {backup_path}")
        return

    with open(backup_path, "r", encoding="utf-8") as f:
        backup_data = json.load(f)

    print(f"[REVERT] กำลังย้อนการทำงานสำหรับ {len(backup_data)} คู่...")

    for item in backup_data:
        # 1. กู้คืนแถวสแกนกลับเป็นสถานะเดิม
        orig_scan = item["scan_row_original"]
        supabase.table("similarity_matches").update(
            {
                "is_duplicate": orig_scan.get("is_duplicate"),
                "reviewed": orig_scan.get("reviewed"),
                "reviewed_at": orig_scan.get("reviewed_at"),
                "metadata": orig_scan.get("metadata"),
            }
        ).eq("id", orig_scan["id"]).execute()

        # 2. Insert แถว cosine ที่เคยลบกลับเข้ามา
        orig_cosine = item["cosine_row_deleted"]
        supabase.table("similarity_matches").insert(orig_cosine).execute()

    print("[SUCCESS] ย้อนการทำงานเรียบร้อยครบทุกรายการ")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="เคลียร์คู่สินค้าซ้ำซ้อนใน similarity_matches")
    parser.add_argument("--apply", action="store_true", help="เขียนการเปลี่ยนแปลงลงฐานข้อมูลจริง")
    parser.add_argument("--revert", action="store_true", help="ย้อนการเปลี่ยนแปลงจากไฟล์สำรอง")
    args = parser.parse_args()

    supabase_url = os.environ.get("SUPABASE_URL") or os.environ.get("NEXT_PUBLIC_SUPABASE_URL")
    supabase_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")

    if not supabase_url or not supabase_key:
        print("[ERROR] ขาดการตั้งค่า NEXT_PUBLIC_SUPABASE_URL หรือ SUPABASE_SERVICE_ROLE_KEY")
        sys.exit(1)

    supabase = create_client(supabase_url, supabase_key)

    if args.revert:
        execute_revert(supabase, BACKUP_FILE)
        return

    print("[INFO] กำลังดึงข้อมูลทั้งหมดจาก similarity_matches...")
    rows = fetch_all_matches(supabase)
    print(f"[INFO] ดึงข้อมูลมาทั้งหมด {len(rows)} แถว")

    plan = plan_consolidation(rows)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("\n" + "=" * 60)
    print("[PLAN] ผลการวางแผนการรวมคู่สินค้า (Consolidation Plan)")
    print(f" - พบคู่ซ้อนที่ต้องจัดการ: {len(plan.updates)} คู่")
    print(f" - แถวสแกนที่จะอัปเดตคำตัดสิน: {len(plan.updates)} แถว")
    print(f" - แถว cosine ที่จะถูกลบ: {len(plan.deletions)} แถว")
    if plan.skipped_groups:
        print(f" - กลุ่มที่ข้าม/ผิดปกติ: {len(plan.skipped_groups)} กลุ่ม")
        for p1, p2, reason in plan.skipped_groups:
            print(f"   [WARN] {p1} <-> {p2}: {reason}")
    print("=" * 60 + "\n")

    if not args.apply:
        print("[DRY-RUN] ขณะนี้อยู่ในโหมด DRY-RUN (ยังไม่ได้เขียนฐานข้อมูล)")
        print("   ตัวอย่าง 3 คู่แรกที่จะดำเนินการ:")
        for i, item in enumerate(plan.updates[:3], 1):
            print(f"   {i}. Target scan ID: {item['target_id']}")
            print(f"      Pair: {item['pair'][0]} <-> {item['pair'][1]}")
            print(f"      Payload: is_duplicate={item['payload']['is_duplicate']}, reviewed={item['payload']['reviewed']}")
            print(f"      Merged Metadata: {list(item['payload']['metadata'].keys())}")
        print("\nหากต้องการดำเนินการจริง ให้รันด้วยอาร์กิวเมนต์ --apply")
    else:
        execute_apply(supabase, plan, BACKUP_FILE)


if __name__ == "__main__":
    main()
