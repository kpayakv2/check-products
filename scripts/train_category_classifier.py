#!/usr/bin/env python3
"""ฝึกและบันทึกโมเดล Logistic Regression (384-dim) สำหรับจัดหมวดหมู่สินค้า.

ค่าเริ่มต้นใช้ข้อมูล `train` split จาก `src/utils/legacy_dataset.py` (กัน test 595 รายการไว้เสมอ)
และสามารถเปิด `--include-approved-db` เพื่อดึงสินค้าที่ `status='approved'` จาก Supabase มาเสริม
โดยกรอง SKU/ชื่อที่ซ้ำกับ `test` split ออกอัตโนมัติ (Zero Test-Set Leakage)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402
import requests  # noqa: E402
from supabase import create_client  # noqa: E402

from src.api.dependencies import initialize_embedding_model  # noqa: E402
from src.services.category_trainer import train_and_save_category_classifier  # noqa: E402

load_dotenv(BASE_DIR / "taxonomy-app" / ".env.local")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=["train", "all"],
        default="train",
        help="แหล่งข้อมูล legacy: 'train' (ค่าเริ่มต้น, กัน test set) หรือ 'all'",
    )
    parser.add_argument(
        "--include-approved-db",
        action="store_true",
        help="รวมสินค้า status='approved' จาก Supabase (กรอง test split ออกอัตโนมัติ)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="พาธไฟล์ผลลัพธ์ (ค่าเริ่มต้น model_cache/category_logreg.joblib)",
    )
    parser.add_argument(
        "--reload-api",
        action="store_true",
        help="ยิง POST http://127.0.0.1:8000/api/v1/cache/reload หลังฝึกเสร็จ",
    )
    args = parser.parse_args()

    if args.source == "all":
        print("⚠️  คำเตือน: --source all ใช้ข้อมูลทั้งหมด (รวม test split) — อย่าใช้กับวัด accuracy")

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not (url and key):
        print("❌ ไม่พบ SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY", file=sys.stderr)
        return 1

    supabase = create_client(url, key)
    embedding_model = initialize_embedding_model()

    print(f"🎓 กำลังเทรน CategoryClassifier (source={args.source}, include_approved_db={args.include_approved_db})...")
    _, meta = train_and_save_category_classifier(
        supabase_client=supabase,
        embedding_model=embedding_model,
        source=args.source,
        include_approved_db=args.include_approved_db,
        output_path=args.output,
    )
    print(f"✅ เทรนสำเร็จ: {meta['n_samples']} samples, {meta['n_classes']} classes, "
          f"legacy={meta['legacy_count']}, db_added={meta['approved_db_added']}, "
          f"db_excluded_leak={meta['approved_db_excluded_test_leak']}")
    print(f"💾 บันทึกที่ {meta['model_path']} ({meta['size_kb']} KB)")

    if args.reload_api:
        api_base = os.environ.get("FASTAPI_URL", "http://127.0.0.1:8000")
        try:
            resp = requests.post(f"{api_base}/api/v1/cache/reload", timeout=10)
            resp.raise_for_status()
            print(f"🔄 รีโหลดแคช FastAPI สำเร็จ: {resp.json()}")
        except requests.RequestException as exc:
            print(f"⚠️  รีโหลด FastAPI ไม่สำเร็จ ({exc})", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
