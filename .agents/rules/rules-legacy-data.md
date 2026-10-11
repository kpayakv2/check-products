---
name: rules-legacy-data
description: |
  ขั้นตอนใช้ข้อมูลสินค้าเก่า 3,103 รายการที่คนจัดหมวดไว้ (ground truth) — โหลด, ขุดคีย์เวิร์ด, นำเข้า, ตรวจซ้ำ
  ใช้เมื่อ: แตะ input/รายการสินค้าพร้อมหมวดหมู่_AI.txt · รันหรือแก้ scripts/mine_keywords_from_legacy.py, import_legacy_products.py, recheck_legacy_categories.py · วัด accuracy · ทำงานหน้า /data-quality → Recheck · แก้ keyword_rules ที่ match_type='mined_legacy'
trigger: model_decision
---

# Legacy Data Workflow (added 2026-08-26)

> บ้านรายละเอียดของ [`AGENTS.md`](../../AGENTS.md) § Legacy Data — ถ้าไฟล์นี้ขัดกับ `AGENTS.md` ให้ถือ `AGENTS.md` เป็นหลัก แล้วแก้ไฟล์นี้ให้ตรง

The 3,103 human-categorised products in `input/รายการสินค้าพร้อมหมวดหมู่_AI.txt` are the system's ground truth. Load them via `src/utils/legacy_dataset.py` — it handles the double encoding (UTF-16 wrapping cp874) and the stratified train/test split. Never mine keywords from the test split.

Pipeline, in order:
1. `scripts/mine_keywords_from_legacy.py` — builds `keyword_rules` (`match_type='mined_legacy'`). `--source all` for production, `--source train` to make accuracy measurable. The accuracy test auto-skips when rules were mined from all data, so re-mine with `--source train` before trusting a number.
2. `scripts/import_legacy_products.py` — loads the 3,103 products with their human categories.
3. `scripts/recheck_legacy_categories.py` — AI re-classifies them, writing `product_category_suggestions` (`suggestion_method='recheck_legacy'`) with `product_id` set. ~20% disagree with the human label.
4. Review the disagreements at **/data-quality → ตรวจซ้ำของเก่า (Recheck)**. Confirming updates `products.category_id` in place, writes `review_history`, and calls `/api/v1/learn/verify` so the system keeps learning.

The two gotchas that cost real debugging time (FastAPI caching `keyword_rules`, and `INTERNAL_API_SECRET`) apply beyond this workflow, so they stay in `AGENTS.md` § Legacy Data.
