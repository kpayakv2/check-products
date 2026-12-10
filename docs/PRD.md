# Product Requirements Document (PRD) — Thai Product Taxonomy Manager & Similarity Checker
*(เอกสารความต้องการระบบ — ระบบจัดการหมวดหมู่สินค้าไทยและตรวจสอบความคล้ายคลึง)*

**ชื่อโปรเจกต์:** Thai Product Taxonomy Manager & Similarity Checker (ระบบจัดการหมวดหมู่สินค้าไทยและตรวจสอบความคล้ายคลึง)  
**สถานะ:** ฉบับปรับปรุงให้ตรงกับสถาปัตยกรรมจริง (Production Local Dev)  
**วันที่ปรับปรุงล่าสุด:** 7 ธันวาคม 2026

---

## 1. ภาพรวมโครงการ (Project Overview)
วัตถุประสงค์เพื่อสร้างระบบจัดการโครงสร้างหมวดหมู่สินค้าไทย (Thai Product Taxonomy) และการจับคู่ความคล้ายคลึงของสินค้า (Deduplication / Similarity Matching) เพื่อตรวจหาความซ้ำซ้อนในคลังข้อมูลเดิม (Internal Catalog Audit), คัดกรองสินค้านำเข้าเฉพาะตัวใหม่, และส่งออกไฟล์นำเข้าเครื่องขายหน้าร้าน (POS Export) รองรับการขยายสู่ระดับ 10,000+ SKU
* **ความแม่นยำเป้าหมาย (Accuracy):** ห้าม regress จาก baseline ที่วัดได้จริงใน `tests/integration/test_classification_accuracy.py` — ปัจจุบัน Hybrid (LogReg 85% + Keyword/คำพ้อง 15%) วัดได้ **89.2%** top-1 หมวดย่อย (`531/595`), **94.5%** top-3, และ **91.9%** หมวดหลัก (ดู [AGENTS.md](../AGENTS.md) กฎเหล็กข้อ 6)
* **สถาปัตยกรรมการประมวลผล:** ไฮบริด (Hybrid Algorithm) แบ่งเป็นหัว Logistic Regression บน Embedding 85% และ Keyword/คำพ้องที่ล้างแล้ว 15% ร่วมกับ Numeric Identity Rules (`classify_pair`), Stage-2 `RandomForestClassifier` (16 features), และ AI Agent Judge (`reviewed=false`, `metadata.agent_judge`)
* **รูปแบบการติดตั้ง:** รันเป็นระบบ Local Production บน Windows (Win32) รองรับการเข้าถึงผ่าน LAN ในออฟฟิศ (ผ่าน Next.js reverse proxy พอร์ต 3000)

---

## 2. ขอบเขตการทำงาน (Scope & Use Cases)
1. **ระบบจัดการโครงสร้างหมวดหมู่ (Taxonomy Management):**
   * ผู้ใช้สามารถเพิ่ม ลบ หรือแก้ไขโครงสร้างหมวดหมู่สินค้า (Taxonomy Tree) และคำพ้อง (Synonyms) ผ่าน Next.js UI + Service-Role API Routes (`/api/taxonomy*`, `/api/synonyms*`)
   * กำหนดและจัดการคำสำคัญ (Keywords) และกฎสำหรับจับคู่คำสำคัญ (`keyword_rules` รวมถึง `mined_legacy` และ `auto_learned`) ในแต่ละหมวดหมู่
2. **ระบบวิเคราะห์แนะนำหมวดหมู่สินค้าแบบไฮบริด (Hybrid Classification):**
   * วิเคราะห์หาหมวดหมู่ที่เหมาะสมที่สุดให้กับชื่อสินค้าไทยผ่าน **FastAPI AI Engine** (`POST /api/classify/category`, `POST /api/classify/batch`) *(ยกเลิก Supabase Edge Function `hybrid-classification-local` แล้วใน commit `c46dcc9f`)*
   * ผสมคะแนนจากหัว Logistic Regression ที่เทรนบน Vector Embeddings (384-dim `model_cache/minilm-thai-products-v1` via `EMBEDDING_MODEL_PATH`, `model_cache/category_logreg.joblib`) 85% และการจับคู่คำสำคัญ/คำพ้อง (Keyword Rules) 15%
3. **ระบบตรวจสอบและยุบรวมสินค้าซ้ำ (Product Deduplication, Catalog Audit & AI Agent Judge):**
   * รองรับการอัปโหลดไฟล์นำเข้า `.csv`, `.txt` และ `.xlsx` (`POST /api/v1/import/parse-spreadsheet`) พร้อมตรวจสอบบาร์โค้ดสินค้าหลายรูปแบบ (`8–14` หลัก ทั้ง EAN-13, EAN-8 และ `metadata.alt_barcodes`) ก่อนคำนวณความคล้ายด้วยโมเดลตรวจซ้ำเฉพาะทาง 384-dim (`DEDUP_EMBEDDING_MODEL_PATH`, ค่าตั้งต้น `paraphrase-multilingual-MiniLM-L12-v2`) แบบ chunked cosine similarity ใน **Python RAM** (`chunk_size=512`) ร่วมกับกฎแยกตัวเลข SKU (`src/core/product_identity.py`)
   * บันทึกคู่สินค้าไม่สนทิศทางลง `similarity_matches` (`idx_similarity_matches_unordered_pair`, ADR 0003), รองรับผลวินิจฉัยจาก **AI Agent Judge** ใน `metadata.agent_judge` โดยคง `reviewed = false` จนกว่ามนุษย์จะยืนยัน, และเมื่อกด merge ใน `POST /api/similarity/resolve` ระบบจะโอนบาร์โค้ดฝั่งที่ถูกยุบเก็บไว้ใน `metadata.alt_barcodes` ของสินค้าหลักให้อัตโนมัติ
4. **ลูปการเรียนรู้ป้อนกลับจากมนุษย์ (ML Feedback Loop System):**
   * เมื่อผู้ใช้กดยืนยันหรือแก้ไขหมวดหมู่ผ่านหน้า Data Quality (`Verify` / `Recheck`) ระบบจะอัปเดต `products`, บันทึก `review_history`, และสอนคีย์เวิร์ดเข้า `POST /api/v1/learn/verify`
   * เมื่อผู้ใช้ตัดสินคู่ซ้ำ (`POST /api/similarity/resolve` หรือ `Verify` ด่าน 1) ระบบจะบันทึกคำตัดสินลง `similarity_matches` / `human_feedback` และนำไป Retrain โมเดล `RandomForestClassifier` (**16 features**) ผ่าน `POST /api/v1/learn/retrain` เพื่อใช้ประเมินใน Stage-2 Inference ของระบบตรวจจับสินค้าซ้ำ
5. **การส่งออกเข้าเครื่อง POS (POS Export):**
   * ส่งออกสินค้าใหม่จาก Import Wizard ที่ยืนยันหมวดแล้ว (`status = 'approved'`) และมีราคาขาย (`round(price) > 0`) ผ่าน `GET/POST /api/pos-export` และแท็บที่ 5 ของ `/data-quality` เป็นไฟล์ Tab-delimited 9 คอลัมน์ (CRLF, UTF-8 no BOM, ออก `sku` อัตโนมัติตาม prefix หมวดหลัก)

---

## 3. สถาปัตยกรรมระบบ (System Architecture)
ระบบแยกหน้าที่ระหว่าง Next.js Reverse Proxy/Admin Gate, Supabase Local (DB & Storage), และ FastAPI AI Engine บน Windows (Win32):

```
[ Next.js Frontend UI & API Routes (Port 3000) ]
        │  ├── Edge Middleware (middleware.ts: Cookie Gate)
        │  ├── /api/fastapi/*  ──▶ FastAPI AI Engine (127.0.0.1:8000)
        │  └── /api/supabase/* ──▶ Supabase Gateway (127.0.0.1:54331)
        ▼
[ Supabase Local (Gateway 54331 / PostgreSQL 54325) ] ── (pgvector HNSW + Storage `uploads`)
        ▲
[ FastAPI AI Engine (127.0.0.1:8000) ]
   ├── Model 1: minilm-thai-products-v1 (384-dim, Classification)
   ├── Model 2: paraphrase-multilingual-MiniLM-L12-v2 (384-dim, Dedup in Python RAM)
   └── Numeric Rules (classify_pair) + Stage-2 RandomForest (16 features)
```

* **Frontend UI & Admin API Layer (Next.js 14):**
  * รันที่โฟลเดอร์ `/taxonomy-app` (Port 3000) และใช้ Relative Path (`/api/fastapi`, `/api/supabase`) เพื่อให้เครื่องในวง LAN เข้าใช้งานได้โดยไม่ติด CORS
  * **Authentication & Access Control:** ใช้รหัสผ่านสำนักงานร่วมกันผ่าน `/unlock` (`sha256(INTERNAL_API_SECRET)` ความยาว `>= 16` ตัวอักษร, ตั้ง `secure` อัตโนมัติบน HTTPS — ดู [ADR 0005](../adr/0005-shared-office-unlock-gate.md)) ไม่มีระบบผู้ใช้รายบุคคล (`auth.users` มี 0 แถว) `middleware.ts` กันทุก request ภายใต้ `/api/*` (ทั้ง `GET` และ non-`GET` รวมถึง `/api/supabase/*` และ `/api/fastapi/*` ยกเว้น `/api/unlock` และ `/api/lock`)
* **Database & Storage (Supabase Local):**
  * รันผ่าน Docker Compose ของ Supabase Local (Gateway Port `54331`, Postgres Port `54325`) โดยถอด Edge Functions ออกทั้งหมดแล้ว (`edge_runtime` ปิดอยู่)
  * **RLS:** ใน `public` มี 56 policies โดย **42 ข้อไม่มีทางเป็นจริงได้** เพราะอ้าง `auth.role()` / `auth.uid()` ของระบบล็อกอินที่ไม่มีอยู่ การเขียนข้อมูลทั้งหมดจึงทำผ่าน `supabaseAdmin` (service role) ใน Next.js API Routes เท่านั้น
  * **Vector Index:** `pg_indexes` ปัจจุบันใช้ **`HNSW`** (`products_embedding_idx`, `taxonomy_nodes_embedding_idx`, `m=16, ef_construction=64`, `0` `ivfflat`) ส่วนฝั่ง dedup (`/scan-internal`, `/import-dedup`) คำนวณ cosine similarity แบบ chunked (`chunk_size=512`) ใน Python RAM โดยตรง
* **AI Engine (FastAPI Python):**
  * รันที่โฟลเดอร์ `/src/api` (Port 8000, bind `0.0.0.0` รองรับ LAN — Known Issue `F-002`)
  * บรรจุทั้ง Text Preprocessing (`ThaiTextProcessor`), Vector Embedding 2 โมเดล, Hybrid Classification (`classify.py`), Deduplication + Numeric Rules (`internal_match.py`), และ Continuous Learning (`learn.py`)

---

## 4. โครงสร้างข้อมูลที่สำคัญ (Core Database Schema)
ระบบใช้ Supabase PostgreSQL เป็น Single Source of Truth เพียงแหล่งเดียว (ไม่มี SQLite/human_feedback.db):

* **ตาราง `taxonomy_nodes` (โครงสร้างหมวดหมู่ — 134 โหนด):**
  * `id`: `UUID` (PK), `parent_id`: `UUID` (FK), `level`: `INTEGER`
  * `name_th`: `TEXT` (ชื่อหมวดหมู่ภาษาไทย), `keywords`: `TEXT[]`, `embedding`: `VECTOR(384)` (ดัชนี `HNSW`)
* **ตาราง `products` (ข้อมูลสินค้า):**
  * `id`: `UUID` (PK), `name_th`: `TEXT`, `sku`: `TEXT` (UNIQUE), `category_id`: `UUID` (FK → `taxonomy_nodes`)
  * `status`: `TEXT` (`approved`, `pending_review_category`, `pending_review_dedup`, `rejected`, `duplicate`, `draft`)
  * `price`: `NUMERIC`, `cost`: `NUMERIC`, `barcode`: `TEXT`, `unit_name`: `TEXT`, `vat_flag`: `TEXT` (default `'V'`), `pos_exported_at`: `TIMESTAMPTZ`
  * `metadata`: `JSONB` (`source`, `dedup_bucket`, `clean_name`, `alt_barcodes`, `data_warnings`, ...), `embedding`: `VECTOR(384)` (ดัชนี `HNSW`)
* **ตาราง `similarity_matches` (คู่สินค้าซ้ำและผลตัดสิน):**
  * `id`: `UUID` (PK), `product_a_id`: `UUID` (FK), `product_b_id`: `UUID` (FK) — บังคับคู่ไม่สนทิศทางด้วย `idx_similarity_matches_unordered_pair`
  * `similarity_score`: `DOUBLE PRECISION`, `match_type`: `TEXT`, `algorithm`: `TEXT`, `is_duplicate`: `BOOLEAN`
  * `reviewed`: `BOOLEAN` (**สงวน `true` เฉพาะการตัดสินโดยมนุษย์เท่านั้น**), `metadata`: `JSONB` (เก็บ `resolved_action`, `history`, และ `agent_judge`)
* **ตาราง `keyword_rules` (กฎการจับคู่หมวดหมู่):**
  * `id`: `UUID` (PK), `category_id`: `UUID` (FK), `keywords`: `TEXT[]`, `match_type`: `TEXT` (`mined_legacy`, `contains`, `auto_learned`, ...)

---

## 5. ความต้องการที่ไม่ใช่ฟังก์ชัน (Non-Functional Requirements - NFR)
* **NFR1 (Windows Local Network Support):**
  * ฝั่ง Python/FastAPI bind/connect ผ่าน `127.0.0.1` เสมอ ไม่ใช่ `localhost` (ปัญหา socket บน Win32; server bind `0.0.0.0` ได้สำหรับ LAN) — ส่วน URL ฝั่ง browser ของ Next.js ใช้ `http://localhost:3000` และ Relative Path (`/api/fastapi`, `/api/supabase`) เพื่อรองรับเครื่องอื่นในวง LAN ดู [`AGENTS.md`](../AGENTS.md) § Windows / PowerShell
* **NFR2 (Resource Management):**
  * เดิมตั้งเป้าหมาย FastAPI ไว้ `<= 512 MB` แต่ระบบจริงปัจจุบันโหลดโมเดล 384-dim พร้อมกัน **2 ตัว** ทำให้ใช้ RAM จริงราว **1.89 GB Working Set / 2.35 GB Private** (วัดจริง 2026-12-06) + พื้นที่ `scans`/matrices ใน Python RAM โดยฝั่ง dedup ปรับเป็น chunked cosine scan (`chunk_size=512`) เพื่อลด peak RAM และฐานข้อมูลใช้ `pgvector` HNSW index (`m=16, ef_construction=64`) สำหรับการค้นหาเวกเตอร์แล้ว
* **NFR3 (Clean PC & Persistence):**
  * เก็บข้อมูลฐานข้อมูลผ่าน Docker volume และสำรองข้อมูลด้วย `scripts/backup_db.ps1` (ครอบคลุม Postgres dump + secrets + `model_cache/`)
* **NFR4 (Testing & Verification Enforcement):**
  * ใช้ `pytest` (Backend + accuracy gate), `tsc --noEmit --incremental false` + `jest --ci` (Frontend + mechanical rule tests), และ **Playwright** (`taxonomy-app/e2e/`) แทน Puppeteer

---

## 6. เครื่องมือพัฒนาและซอฟต์แวร์ (Tech Stack & Development Tools)
* **Frontend:** Next.js 14 (React 18), TypeScript (Two-Pillar SSOT via ADR 0004), Supabase JS Client, Tailwind CSS (จำกัดเฉพาะใน `/taxonomy-app` เท่านั้น)
* **Backend Engine:** Python 3.14 (`.venv`), FastAPI, Sentence-Transformers, Scikit-learn (`RandomForestClassifier`), Pytest
* **Database:** Supabase Local Docker CLI (PostgreSQL 17 + `pgvector` extension, `HNSW` indexes)
* **AI Models (384-dim):** `model_cache/minilm-thai-products-v1` (Classification) + `paraphrase-multilingual-MiniLM-L12-v2` (Deduplication)
* **Testing:** Pytest (Backend API), Jest + TypeScript (Frontend/Rules), Playwright (E2E UI)
* **Canonical Rules:** [`AGENTS.md`](../AGENTS.md) (Single Canonical Rule File — `CLAUDE.md` imports `@AGENTS.md`)
