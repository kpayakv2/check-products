# 🔌 API Reference (Single Source of Truth)

**อัปเดตล่าสุด:** 2026-12-09
**Project Constitution:** อ้างอิงตาม [AGENTS.md](../../AGENTS.md) และ [ADR 0004](../adr/0004-two-pillar-single-source-of-truth-types.md)

ระบบ API ของโปรเจกต์แบ่งออกเป็น 2 เสาหลัก:
1. **FastAPI AI Engine (Port 8000):** ให้บริการโมเดล Machine Learning, การประมวลผลข้อความไทย, และ Vector Embeddings (384-dim)
2. **Next.js Administrative Routes (Port 3000):** จัดการสิทธิ์, อัปเดตฐานข้อมูลผ่าน Service Role (`supabaseAdmin`), และทำหน้าที่เป็น Proxy Gateway

---

## 🧠 เสาหลักที่ 1: FastAPI Endpoints (`http://127.0.0.1:8000`)

### 1. หมวด System & Health (`src/api/routers/system.py`)

#### `GET /api/v1/health`
ตรวจสอบสถานะความพร้อมของเซิร์ฟเวอร์และ AI Components
- **Response (200 OK):**
```json
{
  "status": "healthy",
  "timestamp": "2026-10-11T16:00:00.000Z",
  "version": "5.0.0",
  "uptime": 124.5,
  "components": {
    "embedding_model": "operational",
    "dedup_embedding_model": "operational",
    "taxonomy_service": "operational",
    "category_classifier": "operational",
    "ml_dedup_model": "operational"
  }
}
```

#### `POST /api/v1/cache/reload`
รีโหลดแคชในหน่วยความจำของ FastAPI (`taxonomy_nodes`, `synonym_lemmas`/`synonym_terms` ที่ `is_active=true` + `is_verified=true`, pre-tokenized `keyword_rules`, และ `model_cache/category_logreg.joblib`) โดยไม่ต้องรีสตาร์ตเซิร์ฟเวอร์ (ถูกเรียกอัตโนมัติหลังแก้ไขคำพ้องหรือลบกฎใน Next.js และจากสคริปต์ `train_category_classifier.py --reload-api`)
- **Response (200 OK):** `{ "status": "success", "reloaded": { "taxonomy_loaded": true, "categories": 134, "l1_categories": 118, "synonyms_loaded": true, "synonym_mappings": 37, "keyword_rules_loaded": true, "keyword_rules": 143, "logreg_loaded": true, "logreg_classes": 115 }, "processing_time": 0.45 }`

#### `POST /api/v1/clean`
ทำความสะอาดชื่อสินค้าสำหรับขั้นที่ 2 ของ Import Wizard ด้วย `create_import_name_cleaner()` (`src/core/fresh_implementations.py`) — ตัวเดียวกับที่ `/api/v1/match/import-dedup` ใช้ล้างทั้งสองฝั่ง
- **กฎที่ตกลงกับเจ้าของ (2026-12-10):** เก็บ `*` `×` `x` ระหว่างตัวเลข (รวมเป็น `x`), ทศนิยม, `.` หลังอักษรไทย (`มล.` `น.ส.`), `/` และ `:` ระหว่างตัวเลข, `"` (นิ้ว, ยุบ `""` เป็น `"`), `-` ภายในรหัส (`DS-15111`) · ทิ้ง `#`, ` - ` ที่มีช่องว่าง, `( )`, `/` ระหว่างคำ, `+ , & … !`, `"` ที่ครอบทั้งชื่อ · แปลงเลขไทยและตัวพิมพ์เล็ก
- ชื่อที่ล้างแล้วใช้หาของซ้ำเท่านั้น — ขั้นจัดหมวดส่งข้อความเดิมในไฟล์ไป `/api/classify/category` (โมเดลเทรนจากชื่อดิบ: 531/595 เทียบกับ 527/595) และชื่อสินค้าที่บันทึก (`name_th`) ก็คือข้อความเดิมในไฟล์ (ดู `/api/import/commit`)
- **Request Body:**
```json
{
  "texts": ["กระจกด้ามจับ 25*17CM #5114 IMM", "รถเก๋งบังคับวิทยุ 1:16 (MTY)", "ข้าวสาร ๕ กก"]
}
```
- **Response (200 OK):**
```json
{
  "results": [
    { "original": "กระจกด้ามจับ 25*17CM #5114 IMM", "cleaned": "กระจกด้ามจับ 25x17cm 5114 imm" },
    { "original": "รถเก๋งบังคับวิทยุ 1:16 (MTY)", "cleaned": "รถเก๋งบังคับวิทยุ 1:16 mty" },
    { "original": "ข้าวสาร ๕ กก", "cleaned": "ข้าวสาร 5 กก" }
  ],
  "processing_time": 0.005
}
```

---

### 2. หมวด Vector Embeddings (`src/api/routers/embed.py`)

โมเดลที่ใช้งานเป็นเวกเตอร์ขนาด **384 มิติ** ทั้งคู่: จำแนกหมวดหมู่ใช้ `EMBEDDING_MODEL_PATH` (`model_cache/minilm-thai-products-v1`) และตรวจซ้ำใช้ `DEDUP_EMBEDDING_MODEL_PATH` (`paraphrase-multilingual-MiniLM-L12-v2`)

#### `POST /api/embed`
สร้าง Vector สำหรับข้อความเดี่ยว
- **Request Body:**
```json
{
  "text": "กล่องล็อค 560 มล"
}
```
- **Response (200 OK):**
```json
{
  "embedding": [0.0234, -0.0567, 0.0123],
  "dimension": 384,
  "model": "paraphrase-multilingual-MiniLM-L12-v2",
  "processing_time": 0.015
}
```

#### `POST /api/embed/batch`
สร้าง Vectors สำหรับรายการข้อความ
- **Request Body:**
```json
{
  "texts": ["สินค้า ก", "สินค้า ข"]
}
```
- **Response (200 OK):**
```json
{
  "embeddings": [[0.0234, ...], [0.0112, ...]],
  "count": 2,
  "dimension": 384,
  "model": "paraphrase-multilingual-MiniLM-L12-v2",
  "processing_time": 0.028
}
```

---

### 3. หมวด Classification (`src/api/routers/classify.py`)

ใช้อัลกอริทึม Hybrid: **Pre-tokenized Keyword Rules + Synonym Canonicalizer (`15%`) + LogisticRegression บน 384-dim Embedding (`85%`, พร้อม L1 Centroid Cold-Start Fallback)** · รองรับ `method`: `hybrid` (ค่าตั้งต้น), `logreg`, `embedding`, `keyword`

#### `POST /api/classify/category`
จำแนกหมวดหมู่สินค้าเดี่ยว
- **Request Body:**
```json
{
  "product_name": "กาแฟปรุงสำเร็จชนิดผง 3in1",
  "method": "hybrid",
  "top_k": 3
}
```
- **Response (200 OK):**
```json
{
  "product_name": "กาแฟปรุงสำเร็จชนิดผง 3in1",
  "category_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "category_name": "เครื่องดื่มชง",
  "confidence": 0.85,
  "suggestions": [
    {
      "category_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
      "category_name": "เครื่องดื่มชง",
      "confidence": 0.85,
      "method": "hybrid",
      "matched_keyword": "กาแฟ"
    }
  ],
  "auto_approve": true,
  "processing_time": 0.042
}
```
- `auto_approve`: `true` เมื่อโมเดลได้สิทธิ์อนุมัติหมวดเอง (`metadata.auto_approve.enabled` วัดตอน retrain) และ `confidence` ≥ `min_confidence` (0.7) — เฉพาะ `method: hybrid` ซึ่งเป็นสเกลที่วัดไว้ · `/api/classify/batch` คืนค่าเดียวกันในแต่ละผล

#### `POST /api/classify/batch`
จำแนกหมวดหมู่สินค้าเป็นชุด
- **Request Body:**
```json
{
  "products": ["สินค้า 1", "สินค้า 2"],
  "method": "hybrid",
  "top_k": 3
}
```

#### `POST /api/classify/retrain`
ฝึก `CategoryClassifier` (`LogisticRegression`, 384-dim) ใหม่จาก legacy `train` split + สินค้านำเข้าที่คนยืนยันหมวด (`human_confirmed_rows`: `approved`, ไม่ใช่ `legacy_labelled`, ไม่ใช่ `category_decided_by: ml_auto`, กรองตัวที่ชนกับ `test` split ออก) — ไม่มี request body
- **ด่าน:** จัดหมวด legacy `test` split (595) ผ่านเส้นทาง hybrid จริงทั้งโมเดลเดิมและโมเดลใหม่ · ใช้ตัวใหม่เมื่อ top-1 ไม่ลดลง (กฎข้อ 6) ไฟล์เดิมสำรองที่ `category_logreg.joblib.bak` · ไม่งั้น `kept_current`
- **สิทธิ์อนุมัติเอง (`auto_approve`):** วัดจากโมเดลที่ใช้อยู่หลังรอบนั้น — รายการที่มั่นใจ ≥ 0.7, `enabled` เมื่อขอบบน 95% (Clopper–Pearson) ของอัตราผิด ≤ 5% · เก็บใน `metadata` ของไฟล์โมเดล (ไม่มี = ปิด)
- เซิร์ฟเวอร์เรียกเส้นทางเดียวกันเองทุก 10 นาทีเมื่อคนยืนยันหมวดครบ 50 ตัวตั้งแต่รอบก่อน (`retrain_category_if_due`, ตัวนับที่ `category_logreg.joblib.state.json`) — ยังไม่มีปุ่มในหน้าเว็บ เรียกด้วยมือ (curl) ได้ และการเรียกมือกับรอบอัตโนมัติไม่เทรนพร้อมกัน
- **200** `{ "status": "success" | "kept_current", "message": "...", "training": { "n_samples": 2508, "human_confirmed_added": 0, ... }, "test_split": { "current": { "top1_correct": 531, "total": 595 }, "candidate": {...} }, "auto_approve": { "min_confidence": 0.7, "items": 489, "wrong": 9, "upper_bound": 0.0319, "enabled": true }, "processing_time": 109.1 }`
- **503** ไม่มี Supabase · `scripts/train_category_classifier.py` เขียนทับไฟล์ตรงๆ ไม่ผ่านด่านและไม่วัดสิทธิ์ (โมเดลจากสคริปต์จึงอนุมัติเองไม่ได้จนกว่าจะ retrain)

---

### 4. หมวด Deduplication & Matching (`src/api/routers/internal_match.py`)

#### `POST /api/v1/match/scan-internal`
เริ่มงานสแกนหาคู่สินค้าที่ซ้ำซ้อนภายในคลังสินค้า (Background Asynchronous Task) โดยใช้โมเดลสำหรับตรวจซ้ำโดยเฉพาะ (`DEDUP_EMBEDDING_MODEL_PATH`, ค่าตั้งต้น `paraphrase-multilingual-MiniLM-L12-v2`) แยกจากโมเดลจัดหมวด
- **Request Body:**
```json
{
  "threshold": 0.90,
  "limit": 100
}
```
- **Response (200 OK):**
```json
{
  "task_id": "4f9d2d41-1122-3344-5566-778899aabbcc",
  "status": "pending",
  "message": "กำลังยืนยันคิวงานสแกน..."
}
```

#### `GET /api/v1/match/scan-internal/status/{task_id}`
ตรวจสอบความคืบหน้าหรือผลลัพธ์ของงานสแกน
- **Response (200 OK - Processing / Completed):**
```json
{
  "task_id": "4f9d2d41-1122-3344-5566-778899aabbcc",
  "status": "completed",
  "progress": 100,
  "message": "สแกนตรวจสอบเสร็จสิ้นเรียบร้อยแล้ว!",
  "result": {
    "total_scanned": 3028,
    "candidates_found": 7866,
    "skipped_resolved": 6455,
    "ml_different_count": 1298,
    "agent_duplicate_count": 24,
    "agent_different_count": 168,
    "agent_uncertain_count": 58,
    "pairs_found": 1411,
    "results": [
      {
        "id_a": "uuid-1",
        "name_a": "กะละมัง 004 58 สี sp",
        "sku_a": "SKU-001",
        "category_a": "เครื่องใช้ในบ้าน",
        "price_a": 25.0,
        "cost_a": 14.0,
        "barcode_a": "8850001111111",
        "warnings_a": [],
        "id_b": "uuid-2",
        "name_b": "กะละมัง 004 58 สี SP",
        "sku_b": "SKU-002",
        "category_b": "เครื่องใช้ในบ้าน",
        "price_b": 25.0,
        "cost_b": 14.0,
        "barcode_b": "8850001111111",
        "warnings_b": [],
        "similarity": 0.985,
        "ml_prediction": "similar",
        "confidence": 0.985,
        "reason": "ความคล้าย 98.5%",
        "agent_verdict": "duplicate",
        "agent_confidence": 0.97,
        "agent_reason": "ชื่อ รุ่น และสีตรงกัน ต่างแค่ตัวพิมพ์เล็ก-ใหญ่"
      }
    ],
    "processing_time": 1.25,
    "fallback_active": false,
    "system_warnings": []
  },
  "error": null
}
```
- **`fallback_active: true`** = โมเดล ML ตรวจซ้ำใช้ไม่ได้ (เท่านั้น — โมเดลพร้อมแต่ไม่มีคู่ให้ประเมินได้ `false` แก้ 2026-12-13 เดิมได้ `true`) ผลเป็น cosine ล้วน · `system_warnings` บอกเหตุ (รวม `load_error` ของไฟล์โมเดล เช่น เวอร์ชันฟีเจอร์ไม่ตรง หรือโหลดไฟล์ไม่ขึ้น — ค่าเดียวกับ `/health` `ml_dedup_model`) และหน้าตรวจซ้ำแสดงเป็นกล่อง "ระบบ AI ไม่พร้อมใช้งาน" · ML พังระหว่างประเมินได้ข้อความทั่วไป ไม่มี `str(e)` (แก้ 2026-12-13 — เดิมส่งข้อความ exception ดิบถึงจอ)
- `result` เป็น `ScanInternalResponse` (Pydantic) — ชั้นของคิว: `candidates_found` (คะแนน ≥ threshold) → ตัด `skipped_resolved` (คนตัดสินแล้ว หรือกฎตัวเลขว่าคนละสินค้า) → `pairs_found` (เหลือให้คนดู) → ตัดที่ `limit` → `results`
- **ML ไม่ซ่อนคู่และไม่ผลักคู่ตกเพดาน** (ตั๋ว 02 + ตั๋ว 06, 2026-12-06): คู่ที่ ML เดาว่าคนละชิ้นยังอยู่ใน `results` นับไว้ใน `ml_different_count` และติดป้ายข้อมูลเท่านั้น โดยเรียงคู่ที่กฎตัวเลขยืนยันว่า `DUPLICATE` ขึ้นก่อน แล้วเรียงตาม `similarity` จากมากไปน้อย
- **AI Agent Judge (`metadata.agent_judge`):** ดึงข้อมูล `similarity_matches` แบบแบ่งหน้า (`.order("id").range(...)` ไม่ติดเพดาน PostgREST 1,000 แถว) แนบ `agent_verdict` (`duplicate` | `different` | `uncertain`), `agent_confidence`, และเหตุผลภาษาไทย `agent_reason` พร้อมตัวนับสรุป `agent_duplicate_count` / `agent_different_count` / `agent_uncertain_count` โดยคง `reviewed = false` ไว้ให้คนตัดสินจริงผ่าน UI
- ตัวอย่างคิวก่อนเปลี่ยนโมเดล (2026-11-30 กับ `minilm-thai-products-v1` ที่ 0.90) เหลือ `1,411` คู่; หลังแยกใช้ `paraphrase-multilingual-MiniLM-L12-v2` (ตั๋ว 05, 2026-12-06) คิวที่ 0.90 ลดเหลือ `250` คู่ (และหลังจากส่ง AI Agent Judge คัดกรองในฐานข้อมูลแล้ว: ยืนยันซ้ำ `24` คู่, คนละสินค้า `168` คู่, ก้ำกึ่ง `58` คู่)

#### `POST /api/v1/match/import-dedup`
ตรวจจับความซ้ำซ้อนของสินค้านำเข้าเทียบกับฐานข้อมูลสินค้าจริง
- ใช้โมเดลตรวจซ้ำเฉพาะทาง (`DEDUP_EMBEDDING_MODEL_PATH`, ค่าตั้งต้น `paraphrase-multilingual-MiniLM-L12-v2`) ผ่าน in-RAM cache และ `create_import_name_cleaner()` (ตัวเดียวกับ `/api/v1/clean`) ตรงกันทั้งฝั่งนำเข้าและฝั่งสตอก (ไม่ใช้อันเดียวกับ `products.embedding` ที่ใช้จัดหมวด) — กฎอ่านตัวเลข (`classify_pair`) ก็เทียบชื่อที่ล้างแล้วทั้งสองฝั่ง ส่วน `newProduct`/`oldProduct` ที่ส่งกลับเป็นชื่อตามที่ได้รับ/ตามสตอก
- **ส่งชื่อตามไฟล์ ไม่ใช่ชื่อที่ล้างแล้ว** (wizard ทำแบบนี้ตั้งแต่ 2026-12-10): endpoint ล้างเองอยู่แล้ว และ ML ตรวจซ้ำได้ชื่อตามที่ได้รับ ซึ่งต้องเป็นชื่อดิบเหมือนตอนเทรน — ยิงจริง 150 ชื่อ: คู่ในสตอกและกฎตัวเลขเหมือนเดิมทุกชื่อ แต่ส่งชื่อที่ล้างแล้วทำให้ ML ทาย "ไม่ซ้ำ" เกิน 20 ชื่อ
- คัดผู้สมัครจาก **top-20** ที่คะแนน ≥ `threshold`: เลือกคู่ที่กฎตัวเลขยืนยันว่า `DUPLICATE` ก่อน, รองลงมาคือคู่ที่กฎเงียบ (`NEEDS_JUDGMENT`) และตกกลับเป็นอันดับ 1 (`DIFFERENT`) ต่อเมื่อทุกคู่ใน top-20 ติดกฎคนละสินค้า · คู่ที่คะแนน < `threshold` ไม่ถูกส่งกลับ (= ของใหม่)
- **ML ไม่ทิ้งคู่เอง** (ตั๋ว 02 + ตั๋ว 06): ส่งกลับทุกคู่พร้อม `mlPrediction` และ `reason` ให้คนเห็น · frontend (`classifyDedupBucket`) ตัดสินด้วยคะแนน (≥0.95 + `duplicate` + ราคาไม่ต่าง → `duplicate`, ≥0.80 → `review`, ต่ำกว่านั้น → `new`; ถอดกิ่ง `mlPrediction === 'similar'` ที่ `< 0.80` แล้ว)
- **ML ตัดสิน "ไม่ซ้ำ" เองได้ทิศเดียว** (มติเจ้าของ 2026-12-10): ทุกคู่ที่ ML ทำงานมี `mlDifferentProbability` และ `mlAutoNew` (`true` เมื่อโมเดลได้สิทธิ์ตาม `auto_new` และมั่นใจ ≥ `min_proba`) · frontend (`isMlAutoNew`) ใช้เฉพาะคะแนน 0.80–0.95 ที่ `identityVerdict === 'needs_judgment'` → `new` แทน `review` · คู่ที่ ML คิดว่าซ้ำไปถึงคนเสมอ
- **Request Body:**
```json
{
  "products": ["แปรงสีฟันคอลเกต"],
  "barcodes": ["8850001234567"],
  "threshold": 0.75
}
```
- **Behavior Additions (2026-12-07):** รองรับ `barcodes` ขนานกับ `products` เพื่อจับคู่บาร์โค้ด EAN-13 ตรงเป๊ะ (`matchedBy: "barcode_exact"`) ก่อนเปรียบเทียบด้วยเวกเตอร์ (`matchedBy: "embedding"`) และส่งคืน `oldPrice`, `oldCost`, `oldBarcode`, `warnings` สำหรับแสดงหลักฐานใน Import Wizard
- **Response (200 OK):** `ImportDeduplicationResponse` (เปลี่ยนจาก list เปล่าเมื่อ 2026-12-13 — ผู้เรียกในรีโปมีแค่ `DeduplicationStep.tsx` กับเทสต์ ไม่มีใน `scripts/`)
```json
{
  "results": [{ "newProduct": "...", "oldProduct": "...", "similarity": 0.88, "mlPrediction": "similar", "identityVerdict": "needs_judgment", "...": "ฟิลด์อื่นของ ProductMatchResult" }],
  "fallback_active": false,
  "system_warnings": []
}
```
  - `results`: `ProductMatchResult[]` (ฟิลด์ภายในยังเป็น camelCase เหมือนเดิม: `identityVerdict`, `oldCost`, `oldBarcode`, `matchedBy` …) · ซองนอกเป็น `snake_case` แบบเดียวกับ `ScanInternalResponse`
  - `fallback_active: true` เมื่อไม่ได้ใช้โมเดล ML ตรวจซ้ำ (ยังไม่เทรน, โหลดไม่ขึ้น หรือพังระหว่างประเมิน) — ทุกคู่ได้คะแนนจากความคล้ายของชื่ออย่างเดียว และ `mlAutoNew` เป็น `false` ทุกคู่ · ธงบอกสถานะโมเดล จึงเป็น `true` ได้แม้ไม่มีคู่ให้ประเมิน · ผลว่าง (ไม่มีสินค้าเข้า / สตอกว่าง) ตอบ `false`
  - `system_warnings`: ข้อความไทยให้คนอ่าน รวม `load_error` ของโมเดลถ้ามี · **ไม่มี `str(e)`** — เหตุจริงอยู่ใน `logger.exception` ฝั่งเซิร์ฟเวอร์ (กฎ API Contract) · Import Wizard แสดงเป็นแถบเตือน "ตรวจซ้ำรอบนี้ไม่ได้ใช้โมเดล ML" บนขั้นตรวจซ้ำ
- **Error Responses:** `422` (`barcodes` ยาวไม่เท่า `products`), `503` (ต่อ Supabase ไม่ได้), `500` ข้อความทั่วไป

---

### 4b. หมวด Import Spreadsheet Parser (`src/api/routers/import_parse.py`)

#### `POST /api/v1/import/parse-spreadsheet`
แปลงไฟล์ `.xlsx` / `.xls` / `.csv` / `.tsv` จาก multipart form (`file`) เป็น `{ headers, rows, totalRows }` (สูงสุด 50,000 แถว / 10 MB) สำหรับขั้นตอน `ColumnMappingStep`
- **Request:** `multipart/form-data` พร้อมฟิลด์ `file`
- **Response (200 OK):** `{ "headers": ["ชื่อสินค้า", ...], "rows": [{ ... }], "totalRows": 120 }`
- **Error Responses:** `400 Bad Request` (นามสกุลไฟล์ไม่รองรับ, ไฟล์ว่าง, อ่านไม่ได้), `413 Payload Too Large` (> 10 MB)

---

### 5. หมวด Continuous Learning (`src/api/routers/learn.py`)

#### `POST /api/v1/learn/verify`
เรียนรู้หมวดหมู่เมื่อมนุษย์ตรวจสอบยืนยันหมวดหมู่สินค้าใน UI
- **Request Body:**
```json
{
  "product_name": "ผงซักฟอกบรีส เอกเซล 800ก",
  "category_id": "cat-uuid"
}
```

#### `GET /api/v1/learn/status`
ดึงความแม่นยำ (Accuracy) และ Feature Importance ของโมเดล ML ล่าสุด
- `auto_new`: `{min_proba, pairs, wrong, upper_bound, enabled}` — สิทธิ์ตัดสิน "ไม่ซ้ำ → ของใหม่" แทนคน วัดบนชุดทดสอบตายตัวเฉพาะคู่คะแนน 0.80–0.95 ที่ ML มั่นใจว่าไม่ซ้ำ ≥ 0.9 · `enabled` เมื่อขอบบน 95% (Clopper–Pearson) ของอัตราผิด ≤ 5% · ไฟล์โมเดลที่ไม่มีค่านี้ = ปิด

#### `POST /api/v1/learn/retrain`
ทริกเกอร์การเทรนโมเดล ML ใหม่จากข้อมูลรีวิวใน `similarity_matches` (เฉพาะคู่ที่กฎตัวเลขตัดสินไม่ได้)
- คู่ประมาณ 1 ใน 5 ถูกกันไว้เป็นชุดทดสอบตายตัว (`is_holdout_pair` ใช้ชื่อที่ล้างแล้วเป็นกุญแจ) และไม่ถูกใช้เทรน
- โมเดลใหม่ใช้แทนตัวเดิมได้เมื่อบนชุดทดสอบ ทายว่า "ซ้ำ" ผิด (`false_duplicate`) ไม่มากขึ้น และตอบถูก (`correct`) ไม่น้อยลง ไฟล์เดิมถูกสำรองไว้ที่ `feedback_model.joblib.bak`
- เซิร์ฟเวอร์เรียกเส้นทางเดียวกันเองทุก 10 นาทีเมื่อคนตรวจคู่ใหม่ครบ 20 คู่ (`retrain_if_due`, ตัวนับอยู่ที่ `feedback_model.joblib.state.json`) — ปุ่มกับรอบอัตโนมัติไม่เทรนพร้อมกัน
- **200** `{ "status": "success", "data": { ...training_result, "holdout": { "current": {...} | null, "candidate": {...} } } }`
- **200** `{ "status": "kept_current", "message": "...", "data": { "holdout": {...} } }` เทรนได้แต่ไม่ผ่านด่าน ยังใช้โมเดลเดิม
- ทุกรอบวัด `auto_new` ใหม่ด้วยชุดทดสอบล่าสุด (ทั้ง `success` และ `kept_current`) แล้วเก็บไว้ในไฟล์โมเดล — ตอบใน `data.auto_new`
- **400** ข้อมูลไม่พอ (น้อยกว่า 10 คู่)
- ไฟล์โมเดลเก็บ `feature_version` ถ้าไม่ตรงกับ `FeatureExtractor.FEATURE_VERSION` จะไม่ถูกโหลด (`/learn/status` และ `/health` บอกเหตุผล) ต้องเทรนใหม่

#### `GET /api/v1/learn/history`
ดึงประวัติการเทรนโมเดลจากตาราง `ml_training_history`

---

## 🛡️ เสาหลักที่ 2: Next.js API Routes (`http://localhost:3000/api`)

`middleware.ts` บังคับ Session Cookie สำหรับ**ทุก Request ภายใต้ `/api/*` ทั้ง GET และ non-GET** รวมถึง Proxy `/api/supabase/*` และ `/api/fastapi/*` (ยกเว้นเฉพาะ `/api/unlock` และ `/api/lock`; ปิดช่องโหว่ F-001 แล้ว) โดยตรวจความยาว `INTERNAL_API_SECRET` ขั้นต่ำ 16 ตัวอักษรและปฏิเสธค่า default ที่ไม่ปลอดภัย · Route ปกติส่งคืน JSON Envelope: `{ success: boolean, data?: T, error?: string, message?: string }` · Route ที่ห่อด้วย `withErrorHandling` (`utils/error-handler.ts`) แปลง foreign key error ของ Postgres (`23503`) เป็น **409** เมื่อลบ/แก้แถวที่ยังถูกอ้างถึง และ **400** เมื่อเขียนแถวที่ชี้ไปหาสิ่งที่ไม่มีอยู่ (เดิมเป็น 500 "Database constraint violation")

| Route Path | Methods | หน้าที่และความรับผิดชอบ |
|---|---|---|
| `/api/unlock` | POST | ปลดล็อก Session Cookie (30 วัน, `secure` เมื่ออยู่บน HTTPS) ด้วย `INTERNAL_API_SECRET` |
| `/api/lock` | POST | ลบคุกกี้ Session เพื่อล็อกหน้าระบบ |
| `/api/import/history` | GET | ดึงประวัติการนำเข้าไฟล์จากตาราง `imports` ผ่าน Service Role |
| `/api/import/commit` | POST | บันทึกชุดสินค้านำเข้า (`name_th`, `sku`, `barcode`, `price`, `cost`, `unit_name`) เข้าสู่ `products`, `imports`, `similarity_matches` · `name_th` = ข้อความเดิมในไฟล์, `cleaned_name` เก็บที่ `metadata.clean_name` และใช้ทำ `embedding` เท่านั้น · คู่ที่บันทึกลง `similarity_matches`: ของซ้ำทุกตัว (`reviewed` เฉพาะเมื่อ `reviewed_by_user`) และของใหม่ที่คนกดว่าไม่ซ้ำในขั้นรีวิว (`is_duplicate: false`, `reviewed: true`) — ของใหม่ที่ ML ตัดสินเอง (`ml_auto_new`) บันทึกคู่ `match_type: import_ml_new`, `reviewed: false`, `labelled_by: ml_auto` และ `metadata.dedup_decided_by: ml_auto` ที่สินค้า (ตามรอยได้ ไม่สอน ML) — ของใหม่ที่เครื่องตัดสินด้วยคะแนนไม่บันทึก · `action: categorize` เติมหมวด และเมื่อ `assignments[].auto_approved` กับสินค้าที่ยัง `pending_review_category` → `status: approved` + `metadata.category_decided_by: ml_auto` (ไม่ประทับ `reviewed_at`, ไม่ถูกนำไปเทรน) · ตอบ `{ success, updated, auto_approved, suggestions }` นับเฉพาะแถวที่ถูกแก้จริง |
| `/api/taxonomy` | POST | สร้างโหนดหมวดหมู่ใหม่ใน `taxonomy_nodes` |
| `/api/taxonomy/[id]` | PUT, DELETE | แก้ไขหรือลบโหนดหมวดหมู่ (ไม่เจอแถว → 404) · DELETE ลบหมวดย่อย/`keyword_rules`/`product_category_suggestions` ตาม (cascade) แต่ถ้ายังมี `products`, `regex_rules` หรือ `review_history` ชี้มาที่หมวดนั้นหรือหมวดย่อยตัวไหน → **409** `{success:false, error}` ข้อความไทยพร้อมจำนวนรวมหมวดย่อย เช่น "หมวดนี้ยังมีสินค้า 7 รายการ (รวมหมวดย่อย) ย้ายสินค้าออกก่อนจึงจะลบได้" (นับหลังฐานข้อมูลปฏิเสธ ถ้านับไม่ได้ยังเป็น 409 ข้อความกลาง ๆ) · ผู้เรียก: ปุ่มลบในหน้า `/taxonomy` แสดง `error` เป็น toast |
| `/api/synonyms` | POST | สร้างชุดคำพ้องเสียง/คำพ้องรูป (`synonym_lemmas`, `synonym_terms`) |
| `/api/synonyms/[id]` | PUT, DELETE | แก้ไข `synonym_lemmas` พร้อมแทนที่ชุด `synonym_terms` (รองรับ `is_verified`) หรือลบคำพ้อง และแจ้ง FastAPI รีโหลดแคช |
| `/api/keyword-rules/[id]` | DELETE | ลบกฎ Keyword Rule จากตาราง `keyword_rules` ผ่าน service role (ไม่เจอแถว → 404) และแจ้ง FastAPI รีโหลดกฎ · ผู้เรียก: แท็บเรียนรู้ของ AI ในศูนย์ตรวจข้อมูล และแท็บกฎ Keyword ใน `/settings` |
| `/api/similarity/resolve` | POST | จัดการคู่สินค้าซ้ำ (Action: `merge` หรือ `keep_both`) |
| `/api/recheck` | GET, POST | ดึงคู่สินค้าสำหรับตรวจซ้ำ (Recheck) และบันทึกผลการยืนยัน |
| `/api/verify` | POST | ยืนยันเดี่ยว (`keep`, `discard`, `confirm_category` พร้อมแก้ไข `price`/`unit_name`/`barcode` inline) หรืออนุมัติแบบกลุ่ม (`batch_confirm_category`) และส่งต่อการเรียนรู้ไปยัง FastAPI `/learn/verify` · `keep`/`discard` บันทึกคู่ที่คนตัดสินลง `similarity_matches` (คู่กับ `metadata.matched_product_id`) ให้ ML ตรวจซ้ำเรียนรู้ และตอบ `data.feedback_recorded` (false เมื่อแถวไม่มีสินค้าที่ถูกจับคู่) · `discard` เปลี่ยนสถานะเป็น `rejected` แทนการลบแถว เพราะลบแล้วคู่จะหายตาม FK |
| `/api/pos-export` | GET, POST | พรีวิว (GET) และ export (POST) สินค้าใหม่ที่ยืนยันหมวดแล้วและมีราคา เป็นไฟล์ POS |

---

### รายละเอียด Route สำคัญ

#### `GET` / `POST /api/pos-export`
คิวคือสินค้าที่ `metadata.source='import_wizard'`, `metadata.dedup_bucket='new'` และ `pos_exported_at` ว่าง · **พร้อมส่ง** เมื่อ `status='approved'` และราคาปัดเป็นจำนวนเต็มแล้วมากกว่า 0 · สถานะ `rejected`/`duplicate` ไม่นับ

- `GET` (ต้อง unlock) คืน `{success, data: {total, issues, preview, blocked}}` และซ้ำคีย์เดียวกันไว้ชั้นบนสุด · `total`/`preview` นับเฉพาะรายการพร้อมส่ง · `blocked = {total, unconfirmed, missing_price}` (หนึ่งรายการติดได้ทั้งสองเหตุ)
- `POST` รับ `{mark_exported?: boolean}` (ค่าตั้งต้น `true`) คืนไฟล์ `text/plain` · ออก `sku` และตั้ง `pos_exported_at` เฉพาะรายการพร้อมส่ง · ไม่มีรายการพร้อมส่งตอบ `409` พร้อมเหตุผล

#### `POST /api/similarity/resolve`
จัดการสะสางคู่สินค้าที่ซ้ำซ้อนภายในคลังสินค้า (Merge หรือ Keep Both) ตาม [ADR 0003](../adr/0003-unordered-product-pairs.md)

- **พฤติกรรมและการทำงาน:**
  - ค้นหาคู่สินค้าแบบสมมาตร (Symmetric lookup): ค้นหาทั้ง `(id_a, id_b)` และ `(id_b, id_a)` ใน `similarity_matches`
  - ไม่เขียนทับ `algorithm`, `match_type`, หรือ `similarity_score` เดิมของเครื่อง (Preserve machine guesses)
  - กรณีตัดสินซ้ำ: บันทึกการตัดสินเดิมเก็บไว้ใน `metadata.history` อัตโนมัติ
  - หาก `action === 'merge'`: ปรับสถานะสินค้าที่ไม่ได้ถูกเลือกเป็น `status = 'duplicate'`
  - รับข้อมูลการคาดเดาของโมเดล `ml_prediction` และ `confidence` จากหน้า UI เพื่อบันทึกคงไว้ใน metadata

- **Request Body (`SimilarityResolveInput`):**
```json
{
  "action": "merge",
  "id_a": "e6745138-1a52-4e4b-975d-31bb363a0cfb",
  "id_b": "f8a7e089-f5ba-411a-a038-f8604314c107",
  "keep_id": "e6745138-1a52-4e4b-975d-31bb363a0cfb",
  "similarity": 0.985,
  "ml_prediction": "similar",
  "confidence": 0.985
}
```

| ฟิลด์ | ชนิดข้อมูล | จำเป็น | รายละเอียด |
|---|---|---|---|
| `action` | `"merge" \| "keep_both"` | ใช่ | การตัดสินใจของมนุษย์ |
| `id_a` | `string` (UUID) | ใช่ | รหัสสินค้า A |
| `id_b` | `string` (UUID) | ใช่ | รหัสสินค้า B |
| `keep_id` | `string` (UUID) | ใช่เมื่อ action='merge' | รหัสสินค้าหลักที่ต้องการคงไว้ในระบบ |
| `similarity` | `number` (0..1) | ไม่ (default 1.0) | ค่าความคล้ายคลึง |
| `ml_prediction` | `string` | ไม่ | คำทำนายเดิมของโมเดล ML (เช่น "similar", "different") |
| `confidence` | `number` (0..1) | ไม่ | ค่าความเชื่อมั่นเดิมของ ML |

- **Response (200 OK):**
```json
{
  "success": true,
  "message": "Products successfully merged. Duplicate product set to duplicate status."
}
```
*(กรณี keep_both: message จะเป็น `"Decided to keep both products. Recorded exception in similarity matches."`)*

- **Error Responses:**
  - `400 Bad Request`: Validation error (UUID ไม่ถูกต้อง หรือไม่มี `keep_id` ในกรณี `merge`)
  - `429 Too Many Requests`: เรียกเกินขีดจำกัด Rate Limit (20 ครั้งต่อนาทีต่อ IP)
  - `500 Internal Server Error`: ข้อผิดพลาดฝั่งเซิร์ฟเวอร์หรือฐานข้อมูล

