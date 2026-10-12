#!/usr/bin/env python3
"""สร้างข้อมูลฝึกสอนคู่สินค้าซ้ำ/ไม่ซ้ำ ลงตาราง `similarity_matches`

ทำไมต้องมี: `retrain_model()` อ่านเฉพาะ `similarity_matches` ที่ `reviewed=true`
แต่ไม่มีโค้ดไหนในระบบเขียนลงตารางนี้เลย — `internal_match.py` มีแค่ read (บรรทัด 109)
ผลการสแกนเก็บใน dict ในหน่วยความจำ (`SCAN_TASKS`) จึงหายทุกครั้งที่รีสตาร์ท
ทำให้ ML ไม่มีทางมีข้อมูลเทรน

เกณฑ์แบ่งชั้นตาม `taxonomy-app/DEDUPLICATION_WORKFLOW.md`:
    ความคล้าย >= 0.95        → ซ้ำ (เฉลยอัตโนมัติ)
    0.75 <= ความคล้าย < 0.95 → ให้คนตัดสิน (เข้าคิวรีวิว)
    ความคล้าย < 0.75         → ไม่ซ้ำ (เฉลยอัตโนมัติ)

ข้อควรรู้เรื่องคุณภาพเฉลย: เฉลยอัตโนมัติสองปลายมาจากเกณฑ์ความคล้ายเอง โมเดลจึงเรียน
"ค่าความคล้ายสูง = ซ้ำ" เป็นพื้นฐานก่อน คุณค่าจริงจะมาเมื่อคนรีวิวคู่ในช่วงกลาง
ซึ่งเป็นช่วงที่ความคล้ายอย่างเดียวตัดสินไม่ได้ แล้วเทรนซ้ำ

**ไม่ประทับ reviewed=true ให้เฉลยอัตโนมัติอีกแล้ว** — คำนั้นหมายถึงคนตัดสินเท่านั้น (CONTEXT.md)
สคริปต์นี้เคยประทับ true ให้ทั้งสองปลาย ทำให้ ML เอาเฉลยของเกณฑ์ความคล้ายไปสอนตัวเอง และคู่ที่
embedding จับผิด (`หม้อหู #22` ↔ `#28` ได้ 0.996) ถูกซ่อนจากคนถาวร ข้อมูล 1,344 แถวที่เคยสร้างไว้
ถูกปลดป้ายแล้วด้วย scripts/unmark_machine_reviewed_matches.py ผลคือสคริปต์นี้ปั๊มข้อมูลฝึกให้ ML
ไม่ได้อีก — ข้อมูลฝึกต้องมาจากคนตรวจคู่ในช่วงกลางเท่านั้น (tests/unit/test_reviewed_means_human.py
บังคับกฎนี้) ที่เหลือคือใช้สร้างคิวให้คนตัดสิน

รันซ้ำได้ — เพิ่มเฉพาะคู่ใหม่เท่านั้น ไม่ลบหรือเขียนทับแถวเดิม (เพื่อปกป้องคำตัดสินของคนและ ID เดิมตาม ADR 0003)

    .venv/Scripts/python.exe scripts/build_similarity_training_data.py --dry-run
    .venv/Scripts/python.exe scripts/build_similarity_training_data.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv  # noqa: E402
from supabase import create_client  # noqa: E402

load_dotenv(BASE_DIR / "taxonomy-app" / ".env.local")

ALGORITHM = "legacy_embedding_scan"
SOURCE = "legacy_labelled"

DUPLICATE_THRESHOLD = 0.95
REVIEW_THRESHOLD = 0.75

# เลือก negative จากช่วงที่ใกล้เส้นแบ่งด้วย เพราะคู่ที่ต่างกันชัดเจนอยู่แล้วสอนอะไรโมเดลไม่ได้มาก
HARD_NEGATIVE_FLOOR = 0.55


def fetch_existing_pairs(supabase) -> set[tuple[str, str]]:
    """ดึงคู่ที่มีอยู่แล้วทั้งหมดใน similarity_matches (แบบไม่สนลำดับ) เพื่อใช้ข้าม"""
    existing_pairs: set[tuple[str, str]] = set()
    offset = 0
    while True:
        res = (
            supabase.table("similarity_matches")
            .select("product_a_id, product_b_id")
            .range(offset, offset + 999)
            .execute()
        )
        batch = res.data or []
        for r in batch:
            a, b = r.get("product_a_id"), r.get("product_b_id")
            if a and b:
                pair = (a, b) if a < b else (b, a)
                existing_pairs.add(pair)
        if len(batch) < 1000:
            break
        offset += 1000
    return existing_pairs


def filter_new_rows(candidate_rows: List[dict], existing_pairs: set[tuple[str, str]]) -> List[dict]:
    """กรองเอาเฉพาะคู่ที่ยังไม่เคยมีในฐานข้อมูล และไม่ซ้ำกันเองในชุดที่จะเพิ่ม"""
    new_rows: List[dict] = []
    seen = set(existing_pairs)
    for r in candidate_rows:
        a, b = r["product_a_id"], r["product_b_id"]
        pair = (a, b) if a < b else (b, a)
        if pair not in seen:
            new_rows.append(r)
            seen.add(pair)
    return new_rows


def fetch_products(supabase) -> List[dict]:
    products: List[dict] = []
    page = 0
    while True:
        rows = (
            supabase.table("products")
            .select("id, name_th, embedding")
            .eq("metadata->>source", SOURCE)
            .not_.is_("embedding", "null")
            .range(page * 1000, page * 1000 + 999)
            .execute()
            .data
        )
        products.extend(rows)
        if len(rows) < 1000:
            return products
        page += 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-queue-size", type=int, default=400,
                        help="จำนวนคู่ช่วงกลางที่ส่งให้คนรีวิว (เรียงจากคล้ายมากสุด)")
    parser.add_argument("--negatives", type=int, default=700,
                        help="จำนวนคู่ 'ไม่ซ้ำ' ที่ใช้เป็นตัวอย่างฝั่งตรงข้าม")
    parser.add_argument("--dry-run", action="store_true", help="แสดงผลอย่างเดียว")
    args = parser.parse_args()

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not (url and key):
        print("❌ ไม่พบ SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY", file=sys.stderr)
        return 1

    supabase = create_client(url, key)
    products = fetch_products(supabase)
    if len(products) < 2:
        print("❌ สินค้าไม่พอ — รัน scripts/import_legacy_products.py ก่อน", file=sys.stderr)
        return 1

    ids = [p["id"] for p in products]
    names = [p["name_th"] for p in products]
    matrix = np.array(
        [json.loads(p["embedding"]) if isinstance(p["embedding"], str) else p["embedding"]
         for p in products],
        dtype=np.float32,
    )
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    print(f"📦 สินค้า {len(ids)} รายการ")

    similarity = matrix @ matrix.T
    rows_i, rows_j = np.triu_indices(len(ids), k=1)
    scores = similarity[rows_i, rows_j]
    print(f"🔗 คู่ทั้งหมด {len(scores):,}")

    duplicates = np.flatnonzero(scores >= DUPLICATE_THRESHOLD)
    review_band = np.flatnonzero((scores >= REVIEW_THRESHOLD) & (scores < DUPLICATE_THRESHOLD))
    hard_negatives = np.flatnonzero((scores >= HARD_NEGATIVE_FLOOR) & (scores < REVIEW_THRESHOLD))

    # ช่วงกลางมีเป็นหมื่นคู่ เกินกว่าคนจะรีวิวไหว จึงเอาเฉพาะคู่ที่คล้ายที่สุด
    # (เอกสาร workflow แนะนำให้ "ตรวจสอบสินค้าที่มี similarity สูงก่อน")
    review_band = review_band[np.argsort(-scores[review_band])][: args.review_queue_size]

    rng = random.Random(42)
    negatives = list(hard_negatives)
    rng.shuffle(negatives)
    negatives = negatives[: args.negatives]

    print(f"   ซ้ำ (>= {DUPLICATE_THRESHOLD}, เฉลยอัตโนมัติ) : {len(duplicates):,}")
    print(f"   ให้คนดู ({REVIEW_THRESHOLD}-{DUPLICATE_THRESHOLD})        : {len(review_band):,} "
          f"(จากทั้งหมด {int(((scores >= REVIEW_THRESHOLD) & (scores < DUPLICATE_THRESHOLD)).sum()):,})")
    print(f"   ไม่ซ้ำ (เฉลยอัตโนมัติ)              : {len(negatives):,}")

    def build(index_array, *, is_duplicate: bool | None, reviewed: bool, match_type: str):
        built = []
        for k in index_array:
            a, b = int(rows_i[k]), int(rows_j[k])
            a_id, b_id = ids[a], ids[b]
            a_name, b_name = names[a], names[b]
            if a_id > b_id:
                a_id, b_id = b_id, a_id
                a_name, b_name = b_name, a_name
            built.append({
                "product_a_id": a_id,
                "product_b_id": b_id,
                "similarity_score": float(scores[k]),
                "match_type": match_type,
                "algorithm": ALGORITHM,
                "is_duplicate": is_duplicate,
                "reviewed": reviewed,
                "metadata": {
                    "product_a_name": a_name,
                    "product_b_name": b_name,
                    "labelled_by": "pending_human" if is_duplicate is None else "threshold",
                },
            })
        return built

    rows = (
        build(duplicates, is_duplicate=True, reviewed=False, match_type="auto_duplicate")
        + build(negatives, is_duplicate=False, reviewed=False, match_type="auto_different")
        + build(review_band, is_duplicate=None, reviewed=False, match_type="needs_review")
    )

    print("🔍 กำลังตรวจสอบคู่ที่มีอยู่แล้วในฐานข้อมูล (ADR 0003)...")
    existing_pairs = fetch_existing_pairs(supabase)
    print(f"   พบคู่ที่มีอยู่แล้ว {len(existing_pairs):,} คู่")

    new_rows = filter_new_rows(rows, existing_pairs)
    skipped_count = len(rows) - len(new_rows)
    print(f"   ข้ามคู่ที่มีอยู่แล้ว {skipped_count:,} คู่ (จะเพิ่มใหม่ {len(new_rows):,} คู่)")

    if args.dry_run:
        print(f"\n(dry-run — จะเขียน {len(new_rows):,} แถวใหม่)")
        for row in new_rows[:3]:
            print(f"   {row['similarity_score']:.3f} {row['metadata']['product_a_name'][:28]} "
                  f"| {row['metadata']['product_b_name'][:28]}")
        return 0

    if not new_rows:
        print("✅ ไม่มีคู่ใหม่ที่ต้องเพิ่ม (ทุกคู่มีในฐานข้อมูลแล้ว)")
        return 0

    inserted = 0
    for start in range(0, len(new_rows), 200):
        batch = new_rows[start : start + 200]
        supabase.table("similarity_matches").insert(batch).execute()
        inserted += len(batch)
        print(f"   บันทึก {inserted:,}/{len(new_rows):,}", end="\r")
    print()

    print(f"✅ บันทึกคู่ใหม่ลง similarity_matches สำเร็จ {inserted:,} แถว (คงแถวเดิมไว้ทั้งหมด)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
