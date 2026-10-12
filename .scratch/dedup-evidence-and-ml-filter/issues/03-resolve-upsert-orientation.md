# 03: ปุ่ม resolve สร้างแถวซ้อนเมื่อทิศทางคู่ (A,B) ต่างจากแถวเดิม

**Labels:** `bug`
**Parent:** [แผนที่](../map.md)
**Blocked by:** —
**Assignee:** —
**Status:** closed (2026-10-12) — แก้ไขและผ่านการตรวจสอบครบทั้ง 6 ขั้นตอนตาม ADR 0003 และกติกาใหม่ (Rule 5, 8, 9)

## ปัญหา

`taxonomy-app/app/api/similarity/resolve/route.ts` บันทึกคำตัดสินด้วย `upsert(..., { onConflict: 'product_a_id, product_b_id' })` ซึ่งไวต่อทิศทาง: คู่ (A,B) กับ (B,A) ถือเป็นคนละคีย์ (constraint `UNIQUE (product_a_id, product_b_id)`) ถ้าแถวในตารางกับแถวที่ route เขียนมีทิศต่างกัน จะ **สร้างแถวใหม่** และแถวเดิมค้าง `reviewed=false`

**สาเหตุจริง (แก้ 2026-10-11 หลังตรวจ DB — ฉบับแรกของตั๋วนี้เขียนผิดว่า "หน้าจอส่ง (B,A) มา"):** route **เรียงไอดีอยู่แล้ว** (`[id_a, id_b].sort()`) ทิศที่หน้าจอส่งมาจึงไม่มีผล ปัญหาอยู่ที่ **แถวเดิมไม่ได้เรียง** — `scripts/build_similarity_training_data.py` เขียนแถว `legacy_embedding_scan` ตามลำดับที่สแกนเจอ ไม่เรียงไอดี (698 แถวที่ยังไม่ตรวจ และ 188 แถวที่ตรวจแล้ว มี `product_a_id > product_b_id`; `import_wizard_dedup` ก็มีอีก 52 แถว) ส่วนแถว `cosine` ทั้ง 104 แถวที่ route เขียนเรียงแล้วทุกแถว ครบทั้ง 31 คู่ที่ซ้อนเป็นแบบเดียวกันหมด: แถว `cosine` ที่เรียงแล้วและคนตัดสินแล้ว (merge 25 · keep_both 6) + แถว `legacy_embedding_scan` ที่ยังไม่เรียงและยังไม่ตรวจ

ผลข้างเคียงอีกข้อ: เมื่อทิศตรงกัน upsert จะเขียน `algorithm='cosine'`/`match_type='semantic'` ทับลงแถวเดิม ทำให้เสียร่องรอยว่าคู่นั้นมาจากการสแกนครั้งไหน

## หลักฐาน (2026-10-11)

SQL เทียบคู่แบบไม่สนทิศ (`LEAST/GREATEST` ของ product_a_id, product_b_id):

- **31 คู่สินค้ามีสองแถว** และทั้ง 31 คู่เป็น "แถวที่คนตัดสินแล้ว + แถวคิวเดิมที่ยังค้างไม่ตรวจ"
- **0 คู่** ที่คำตอบของคนขัดกันเอง
- จาก 89 คู่ที่ผู้ใช้กดวันนี้ มี 27 คู่ที่ตรงกับแถวเดิมแต่สลับทิศ (ใช้ id เดียวกับ fixture ไม่ได้) · 38 คู่ทิศเดิมถูกอัปเดตถูกต้อง

⚠️ ตอนแรกผมนับด้วย `.select()` ตรงๆ ซึ่ง PostgREST ตัดที่ 1,000 แถว (ทั้งตาราง ~1,858) ได้ผลที่ผิด ตัวเลขข้างบนมาจาก SQL ที่ไม่มีเพดาน

## ผลกระทบ

- การสแกนไม่ได้รับผลกระทบ: `reviewed_pairs` สร้างด้วย `tuple(sorted([a, b]))` (สมมาตร) แถวที่ตรวจแล้วยังกันคู่ออกจากคิวได้
- ตัวเลข "คิวที่ค้าง" ใน DB สูงเกินจริง และสคริปต์ที่นับ/กรองจาก `similarity_matches.reviewed=false` (เช่น `apply_human_dedup_labels_r2.py` ที่ตรวจสถานะก่อนเขียน) จะเห็นแถวค้างที่จริงตัดสินแล้ว
- ข้อมูลฝึก ML ไม่ซ้ำ (ใช้เฉพาะ `reviewed=true`)

⚠️ **อันตรายที่เจอระหว่างตรวจ (คนละเรื่องกับตั๋วนี้ แต่อยู่ในไฟล์เดียวกัน):** `build_similarity_training_data.py` ลบ **ทุกแถว** ที่ `algorithm='legacy_embedding_scan'` ก่อนเขียนใหม่ ตอนนี้มี **391 แถว `reviewed=true` ที่เป็นคำตัดสินของคน** อยู่ใต้ algorithm นั้น (สคริปต์ apply_human_dedup_labels อัปเดตแถวเดิมในที่) ถ้ามีใครรันสคริปต์นี้ซ้ำ คำตัดสินของคนจะหายไปด้วย (การลบยังโดนเพดาน 1,000 แถวของ PostgREST จึงหายแค่บางส่วนและเดาไม่ได้ว่าส่วนไหน)

## ทางแก้ที่เสนอ

1. **ที่ route**: route เรียงทิศอยู่แล้ว แต่แค่เรียงไม่พอ — ต้องค้นแถวเดิมแบบสมมาตร (ทั้ง (A,B) และ (B,A)) ก่อน แล้วอัปเดตแถวที่เจอ ถ้าไม่เจอค่อย insert
2. **ที่ DB**: unique index บน `(LEAST(a,b), GREATEST(a,b))` เพื่อกันซ้ำตั้งแต่ต้นทาง ต้องเคลียร์ 31 คู่ก่อนสร้าง index
3. **เคลียร์ข้อมูลเดิม**: สำหรับ 31 คู่ ลบหรือรวมแถวค้างเข้ากับแถวที่ตรวจแล้ว (เก็บแถวที่คนตัดสิน) — สคริปต์ dry-run ก่อน ย้อนได้

ควรเขียนเทสต์ก่อน (route ไม่มีเทสต์ของ `resolve` ตอนนี้): คู่ (B,A) ที่มีแถวเดิม (A,B) ต้องอัปเดตแถวเดิม ไม่สร้างแถวใหม่

## คำตัดสิน (grilling กับผู้ใช้ 2026-10-11 — ตกลงครบ ผู้ใช้ยืนยันว่า "ตรงกับที่เข้าใจ")

หลักการ: **คู่สินค้า** ไม่มีลำดับ มีคำตัดสินของคนได้อันเดียว · **คำเดาของเครื่อง** อยู่คู่กับคำตัดสินของคน ไม่ถูกลบหรือเขียนทับ (`CONTEXT.md`) · เหตุผลเรื่อง index: [ADR 0003](../../../docs/adr/0003-unordered-product-pairs.md)

| # | เรื่อง | ตัดสิน |
|---|---|---|
| Q1 | (A,B) กับ (B,A) | คู่เดียวกัน คำตัดสินเดียว ไม่สนว่าเส้นทางไหนเจอ คู่จากขั้นนำเข้ายังจำฝั่งสินค้านำเข้าได้ แต่เป็นข้อมูลของคู่ |
| Q2 | route อัปเดตแถวเดิม | เขียนเฉพาะช่องของคน (`is_duplicate`, `reviewed`, `reviewed_at`, `metadata.resolved_*`) **ไม่ทับ** `match_type`/`algorithm`/`similarity_score` เดิม คะแนนสดที่หน้าจอคำนวณเก็บแยกใน metadata แถวใหม่ (ไม่มีแถวเดิม) ยังใช้ `semantic`/`cosine` |
| Q3+Q10 | `build_similarity_training_data.py` | เปลี่ยนเป็น **เพิ่มอย่างเดียว**: ไม่ลบอะไรเลย ข้ามคู่ที่มีแถวอยู่แล้วไม่ว่าลำดับไหน (กันคำตัดสินของคน 391 แถวหาย และไม่ทำให้ไอดีที่ fixture v2 อ้างถึงหายไป) แก้ docstring "รันซ้ำได้ — ลบคู่..." ด้วย |
| Q4 | `POST /api/similarity/[id]` | **ทำแล้ว (Package 5 / commit `c46dcc9f`):** ลบ route ออกแล้ว และ `DatabaseService.createSimilarityMatch` ถูกลบแล้ว |
| Q5 | 31 คู่ซ้อน | **เก็บแถวสแกนเดิม** (`legacy_embedding_scan`, ไอดีที่ fixture v2 อ้าง 27 แถว) ย้ายคำตัดสินของคนจากแถว `cosine` ลงไป (`is_duplicate`, `reviewed`, `reviewed_at`, `metadata.resolved_*` รวมกับ metadata เดิม) แล้ว**ลบแถว `cosine`** · สคริปต์ dry-run ก่อน `--apply` · `--revert` ได้ (บันทึกแถวที่ลบไว้ในไฟล์) · ตรวจกับ DB หลังเขียน |
| Q6 | ตัวกันที่ DB | migration `CREATE UNIQUE INDEX ... ON similarity_matches (LEAST(product_a_id, product_b_id), GREATEST(product_a_id, product_b_id))` หลังเคลียร์ 31 คู่ · **ไม่สลับลำดับแถวเดิม** · apply ด้วย `npx supabase migration up --local --include-all` (ห้าม db reset) · รัน `npm run gen:types` |
| Q7 | 44 แถว `cosine` ที่ `created_at` < 2026-09-01 (แถวสแกนที่ถูกทับไปแล้ว คำเดาเดิม/ชื่อ/คะแนนหาย) | **ปล่อยไว้** บันทึกไว้ที่นี่ — คะแนน embedding และกฎตัวเลขคำนวณใหม่จากชื่อได้ ของที่หายจริงคือคำทายของ ML ซึ่งไม่เคยถูกบันทึกอยู่แล้ว (38 จาก 44 มีคะแนนเดิมใน fixture v2 ถ้าวันหนึ่งต้องใช้) |
| Q8 | บันทึกสิ่งที่หน้าจอแสดงตอนกด | ใช่ — `DeduplicationTab` ส่ง `ml_prediction` + `confidence` เพิ่ม (ตอนนี้ส่งแค่ `similarity`) route ตรวจ input ด้วย Zod (Rule 9) และเก็บเป็นคำเดาของเครื่อง ณ ตอนตัดสิน ทั้งแถวใหม่และแถวเดิม ⚠️ ข้อมูลนี้เอนเอียง: มีแต่คู่ที่ ML ไม่ได้ซ่อน |
| Q9 | ตัดสินคู่เดิมซ้ำ | คำตัดสินล่าสุดชนะ เก็บคำตัดสินก่อนหน้าไว้ใน metadata ของแถวเดียวกันเป็นประวัติ · ไม่คืนสินค้าที่ถูกถอดเมื่อเปลี่ยนจาก merge เป็น keep_both (ยังใช้ `undo_wrong_merge.py`) |

ผลตามมา (ไม่ต้องตัดสินเพิ่ม): `scripts/undo_wrong_merge.py` กรอง `.eq("match_type", "semantic")` — หลัง Q5 แถวที่คนกด merge อาจเป็นแถวสแกน ให้กรองด้วย `metadata->>resolved_action='merge'` อย่างเดียว · route `import/commit` ไม่ชนตัวกัน (จับคู่กับสินค้านำเข้าที่เพิ่งสร้าง ไอดีใหม่เสมอ)

ไม่ทำในตั๋วนี้: คืนคำเดาของ 44 แถว · คืนสินค้าอัตโนมัติเมื่อเปลี่ยน merge→keep_both · ตั๋ว 01/02

### ลำดับลงมือที่เสนอ (TDD ตาม AGENTS.md และกติกาใหม่ Rule 8/9)

1. **รัน baseline (เสร็จแล้ว):** `npx jest --ci` ใน `taxonomy-app/` (294 passed) + pytest (201 passed) + `tsc --noEmit` (2 errors เดิมใน synonym.integration.test.ts)
2. **Type SSOT & Jest test ของ `resolve` ก่อนแก้ route (Rule 5, 8, 9):**
   - เพิ่ม type `SimilarityResolveInput` ใน `taxonomy-app/types/index.ts` (Rule 8)
   - ขยาย Jest tests ใน `taxonomy-app/__tests__/api/similarity-resolve.test.ts` ให้ครอบคลุม:
     - มีแถวเดิมไม่ว่าทิศทางไหน ((A,B) หรือ (B,A)) → อัปเดตแถวนั้น ไม่ insert แถวใหม่
     - ไม่ทับ `match_type`/`algorithm`/`similarity_score` เดิม, เก็บ live score ใน metadata
     - ตัดสินซ้ำ → เก็บประวัติการตัดสินก่อนหน้าไว้ใน `metadata.history`
     - รับและบันทึก `ml_prediction` + `confidence` ใน metadata
     - ไม่มีแถวเดิม → insert เรียงไอดี (`prod_a_id < prod_b_id`) พร้อม default `semantic`/`cosine`
   - แก้ `taxonomy-app/app/api/similarity/resolve/route.ts` พร้อม Zod validation สำหรับฟิลด์ใหม่ (Rule 9)
   - แก้ `taxonomy-app/components/data-quality/DeduplicationTab.tsx` ให้ส่ง `ml_prediction` และ `confidence`
3. **สคริปต์เคลียร์ 31 คู่ + Pytest:**
   - เขียนสคริปต์แยกฟังก์ชันบริสุทธิ์สำหรับวางแผนการรวมแถว (pure function เช่น `plan_pair_consolidation`) + เขียน pytest ทดสอบ logic
   - มีโหมด `--dry-run`, `--apply`, และ `--revert` (บันทึกข้อมูลแถวที่ลบไว้ใน JSON เพื่อกู้คืนได้)
   - **หยุดให้ผู้ใช้ดูผล dry-run ก่อน `--apply`**
4. **Migration Unique Index (Rule 8):**
   - เขียน migration `create index on similarity_matches (LEAST(a,b), GREATEST(a,b))`
   - **หยุดให้ผู้ใช้ดูก่อน apply**
   - apply ด้วย `npx supabase migration up --local --include-all` (ห้าม db reset)
   - ตรวจ `pg_indexes` + SQL นับคู่ซ้อน = 0
   - รัน `npm run gen:types` ใน `taxonomy-app/` เพื่อซิงก์ Database Types และเช็ค `type-drift.test.ts`
5. **ปรับปรุงสคริปต์ที่เกี่ยวข้อง:**
   - `build_similarity_training_data.py`: ปรับเป็นเพิ่มอย่างเดียว ไม่ลบแถวเดิม (กันคำตัดสินของคน 391 แถวหาย) + pytest
   - `scripts/undo_wrong_merge.py`: กรองด้วย `metadata->>resolved_action='merge'` แทน `match_type='semantic'`
6. **อัปเดตเอกสารและตรวจซ้ำรอบสุดท้าย (Rule 9):**
   - อัปเดต `docs/api/api-reference.md` สำหรับ request payload และพฤติกรรมใหม่ของ `POST /api/similarity/resolve` ใน commit เดียวกัน
   - ตรวจซ้ำครบ: `npx jest --ci`, pytest, `npx tsc --noEmit`
   - รัน rule tests: `npm test __tests__/rules/`
   - ยืนยัน SQL `LEAST/GREATEST ... HAVING count(*)>1` = 0 แถว
