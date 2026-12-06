# 05: วัดเกณฑ์คะแนน 0.75 / 0.8 / 0.95 ใหม่กับ embedding ตัวปัจจุบัน

**Labels:** `measurement`
**Parent:** [แผนที่](../map.md)
**Blocked by:** —
**Assignee:** —
**Status:** closed (2026-12-06)
**เปิดเมื่อ:** 2026-11-30 (จาก grilling ตั๋ว 02)

## ที่มา

เกณฑ์คะแนนในการตรวจซ้ำไม่เคยผ่านหลัก "วัดกับคนก่อน" ที่ ADR 0002 ใช้กับกฎตัวเลข:

| เกณฑ์ | ใช้ที่ | ที่มา |
|---|---|---|
| 0.95 / 0.8 | `classifyDedupBucket` (`taxonomy-app/utils/price.ts`) | ค่าตายตัวที่มีมาก่อนกฎตัวเลข (ADR 0002 วัดว่าผิด 64% ในกลุ่มที่มั่นใจที่สุด) |
| 0.75 | คะแนนขั้นต่ำของผู้สมัครตอนนำเข้า (`DeduplicationStep.tsx:63`) | ไม่มีบันทึก |
| 0.95 | ค่าตั้งต้นของหน้าสแกน (`DeduplicationTab.tsx:62`) | ไม่มีบันทึก (ผู้ใช้ใช้ 0.90) |

และตั้งแต่ 2026-11-30 embedding เปลี่ยนเป็น `minilm-thai-products-v1` ซึ่งดันคะแนนคู่คนละสินค้าลง (เฉลี่ย 0.81 → 0.70 บน 91 คู่ยาก) เกณฑ์ที่ตั้งกับโมเดลเก่าจึงอาจแบ่งกลุ่มไม่เหมือนเดิม

## ข้อเท็จจริงเพิ่ม (2026-11-30 หลังตั๋ว 02) — เร่งด่วนขึ้น

สแกนจริงที่ 0.90 กับ embedding ใหม่: ถึงเกณฑ์ **7,866** คู่ (เดิม 250) เหลือให้คนดู **1,411** ในนั้น 1,400 คู่เป็นหมวดเดียวกัน · ที่ 0.95 เหลือ 396 — embedding ที่ fine-tune ให้จัดหมวด (centroid) ดึงสินค้าหมวดเดียวกันเข้าหากัน คะแนน cosine จึงไม่ได้วัด "ซ้ำ" แบบเดิมแล้ว · ข้อมูลดิบ: สแกน 0.90 เต็มชุดเก็บไว้ใน scratchpad ของ session นั้น (สร้างใหม่ได้ด้วย `POST /scan-internal` `{"threshold":0.90,"limit":100000}`)

ทางเลือกที่ต้องวัดเทียบ: (ก) หาเกณฑ์ใหม่บน embedding ปัจจุบัน (`minilm-thai-products-v1`) (ข) ใช้ embedding ตัวเดิม (`paraphrase-multilingual-MiniLM-L12-v2`) สำหรับการตรวจซ้ำ แยกจากการจัดหมวด — ต้องเก็บ embedding สองชุดหรือคำนวณสด (สแกนคำนวณสดอยู่แล้ว ทางนำเข้าอ่าน `products.embedding`) (ค) fine-tune อีกตัวสำหรับคู่ซ้ำโดยตรง (Colab)

## งาน

1. เอาคู่ที่คนตัดสินแล้ว (`similarity_matches.reviewed=true` ~569 คู่ + `tests/fixtures/dedup_human_labels_v1.json`) คำนวณคะแนนใหม่ด้วย embedding ปัจจุบัน (ผ่าน `ThaiTextProcessor` เหมือนตอนสแกน)
2. แยกตามคำตอบของกฎตัวเลข (คนละสินค้า / ซ้ำ / เงียบ) แล้ววัดในแต่ละช่วงคะแนนว่าคนตอบ "ซ้ำ" กี่ %
3. หาเกณฑ์ที่ **ฝั่งทิ้ง "มีในสตอกแล้ว" ถูก ≥95%** (เข้มฝั่งทิ้ง ตาม ADR 0002) และดูว่ากลุ่มก้ำกึ่งเหลือกี่ %
4. ระวัง selection bias: คู่ที่คนตัดสินมาจากการสแกนที่ ≥0.90 เป็นส่วนใหญ่ ช่วงคะแนนต่ำมีตัวอย่างน้อย

## เสร็จเมื่อ

มีตัวเลขต่อเกณฑ์ (ขอบล่างความแม่น + จำนวนตัวอย่าง) และคำตัดสินว่าจะคงหรือเปลี่ยน ถ้าเปลี่ยน แก้โค้ดพร้อมเทสต์ในตั๋วเดียวกัน · ทำก่อนตั๋ว 04 เพราะจำนวนคู่ก้ำกึ่งที่ตั๋ว 04 ต้องตัดสินขึ้นกับเกณฑ์ชุดนี้

---

## ปิดตั๋ว (2026-12-06) — ทำตามมติ Swarm (ทางเลือก ข)

1. **ผลวัดจริง (Swarm `.scratch/swarm-dedup/thresholds/report.md`):**
   - ไม่มีเกณฑ์ cosine ใดในกลุ่ม `NEEDS_JUDGMENT` ที่ขอบล่าง 95% (CP95/Wilson) ถึง ≥95% → คงกฎ `identity == 'duplicate'` สำหรับ auto-drop (`100%`, 0 error) และ `identity == 'different'` สำหรับ veto
   - แยกใช้ Model B (`paraphrase-multilingual-MiniLM-L12-v2`) สำหรับตรวจซ้ำ คง Model A (`minilm-thai-products-v1`) ไว้จัดหมวดหมู่ (ชนะ `stock-pair` `n=81`: ROC-AUC `0.9310` vs `0.8958`, `recall@≥0.92 = 100%`, และ Import ไม่หลุด `<0.75`)
2. **สิ่งที่แก้ไข:**
   - `src/api/dependencies.py`, `src/api/api_server.py`, `src/api/routers/system.py`: เพิ่ม `DEDUP_EMBEDDING_MODEL_PATH` (`initialize_dedup_embedding_model`, ค่าตั้งต้น `paraphrase-multilingual-MiniLM-L12-v2`, 384-dim guard)
   - `src/api/routers/internal_match.py`: ใช้ dedup model พร้อม in-RAM cache (`encode_dedup_texts`), `ThaiTextProcessor(remove_all_spaces=False)` ตรงกันทั้ง `/scan-internal` และ `/import-dedup`, และเปลี่ยน `np.argmax` ใน `/import-dedup` เป็น `select_best_import_candidate` (top-20 non-`DIFFERENT`, ให้สิทธิ์ `DUPLICATE` ก่อน)
   - `scripts/reembed_all_products.py`: แก้ `remove_all_spaces=False` และ re-embed สินค้า `approved` ครบ `3,028/3,028` รายการ
   - `taxonomy-app/components/data-quality/DeduplicationTab.tsx`, `src/api/models.py`: ปรับค่าตั้งต้น `scanThreshold` เป็น `0.90`
3. **ผลตรวจซ้ำบนระบบจริง:**
   - `/scan-internal` ที่ `0.90`: คิวเหลือ **`250`** คู่ (ลดจาก `1,411` คู่; `candidates_found=1,581`, `skipped_resolved=1,331`, `0.515s`)
   - `/import-dedup` (`ถาดกลมเลส32cm lh 4413 tlh`, `มีด199 kw`): จับคู่ตรงตัว (`duplicate`, `0.9797` และ `0.9273`) ไม่โดน SKU ผิดวีโต้
   - `tests/integration/test_classification_accuracy.py`: **6/6 passed** (`82.2%` top-1, `92.3%` top-3, `87.4%` main — ไม่ถดถอย)
