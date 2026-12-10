# 🏗️ API Architecture (Single Source of Truth)

**อัปเดตล่าสุด:** 2026-12-07
**หลักการสำคัญ:** 5-Layer Clean Architecture & Two-Pillar Types SSOT ([ADR 0004](../adr/0004-two-pillar-single-source-of-truth-types.md))

---

## 📊 ภาพรวมสถาปัตยกรรม (System Architecture)

```mermaid
graph TD
    subgraph Client
        Browser[Web Browser / LAN Clients]
    end

    subgraph "Next.js Frontend (Port 3000)"
        MW[Edge Middleware: Cookie Gate]
        Pages[App Router Pages]
        Rewrites[Next.js Rewrites Proxy]
        AdminRoutes[Next.js API Routes: Service Role Writes]
    end

    subgraph "FastAPI AI Engine (Port 8000)"
        FastAPI[FastAPI Backend]
        ClsEmb[Model A: minilm-thai-products-v1 384-dim]
        DedupEmb[Model B: paraphrase-multilingual-MiniLM-L12-v2 384-dim]
        Classifier[Hybrid Classification Engine]
        MLSystem[Numeric Rules + RandomForest 16 features]
    end

    subgraph "Supabase Backend (Local Ports 54331 / 54325)"
        Gateway[API Gateway / Kong: 54331]
        Storage[Storage: uploads Bucket]
        Postgres[(PostgreSQL 17: 54325 + pgvector HNSW)]
    end

    Browser --> MW
    MW --> Pages
    MW --> Rewrites
    MW --> AdminRoutes

    Rewrites -->|/api/fastapi/*| FastAPI
    Rewrites -->|/api/supabase/*| Gateway

    AdminRoutes -->|supabaseAdmin (Bypass RLS)| Postgres
    Pages -->|Anon Client (Read-only)| Gateway
    Gateway --> Postgres
    Gateway --> Storage

    FastAPI --> ClsEmb
    FastAPI --> DedupEmb
    FastAPI --> Classifier
    FastAPI --> MLSystem
    FastAPI -->|Direct Connection / PostgREST| Postgres
```

---

## 🏛️ สถาปัตยกรรม 5 ชั้นของระบบ (5-Layer Architecture)

### 1. Presentation & Proxy Layer (Next.js 14)
- **Role:** นำเสนอ UI จัดการ interaction ของผู้ใช้งาน และทำหน้าที่เป็น Reverse Proxy สำหรับ LAN Access ผ่าน Next.js rewrites:
  - `/api/fastapi/:path*` → `http://127.0.0.1:8000/:path*`
  - `/api/supabase/:path*` → `http://127.0.0.1:54331/:path*`
- ป้องกันปัญหา CORS และทำให้ Client บนเครือข่ายสำนักงาน (LAN) เข้าถึง API ได้ผ่าน Port 3000 เดียว

### 2. Next.js Mutation & Boundary Layer (Layer 2 API Routes)
- **Role:** ดูแลงานเขียนข้อมูลที่ต้องใช้สิทธิ์ผู้ดูแลระบบ (Admin Writes), งานอ่านผ่าน service role, การส่งออกไฟล์ POS (`/api/pos-export`), และการตรวจสอบความถูกต้องของข้อมูล (Zod Validation)
- ใช้ `supabaseAdmin` (Service Role Key) สำหรับเขียน/แก้ไข/ลบข้อมูลเพื่อแก้ปัญหา RLS blocking และรับประกันความสม่ำเสมอ
- ได้รับการคุ้มครองด้วย `middleware.ts` ที่บังคับ Session Cookie จาก `/unlock` สำหรับ**ทุก Request ภายใต้ `/api/*` (ทั้ง GET และ non-GET รวมถึง `/api/supabase/*` และ `/api/fastapi/*`)** ยกเว้น `/api/unlock` และ `/api/lock` โดยตรวจความแข็งแรงของ `INTERNAL_API_SECRET` (ขั้นต่ำ 16 ตัวอักษร)

### 3. AI & ML Inference Layer (FastAPI 127.0.0.1:8000)
- **Role:** เครื่องมือคำนวณ Heavy-lifting ด้าน AI และ Machine Learning (ใช้ RAM จริง ~1.89–2.35 GB เมื่อโหลดโมเดล 384-dim ทั้ง 2 ตัวพร้อมกัน):
  - **Model A — Classification Embedding (`EMBEDDING_MODEL_PATH`):** `model_cache/minilm-thai-products-v1` (384-dim, fine-tuned) สำหรับจำแนกหมวดหมู่และ `/api/embed*`
  - **Model B — Dedup Embedding (`DEDUP_EMBEDDING_MODEL_PATH`):** `paraphrase-multilingual-MiniLM-L12-v2` (384-dim) สำหรับ `/scan-internal` และ `/import-dedup` (in-RAM cache + `ThaiTextProcessor(remove_all_spaces=False)`) พร้อมจับคู่บาร์โค้ด EAN-13 ตรงเป๊ะก่อนเวกเตอร์และแนบหลักฐานราคา/ต้นทุน/บาร์โค้ด
  - **Spreadsheet Import Parser:** `/api/v1/import/parse-spreadsheet` รองรับ `.xlsx` / `.xls` / `.csv` / `.tsv` สำหรับขั้นตอน mapping ของ Import Wizard
  - **Hybrid Classification Engine:** จำแนกหมวดหมู่สินค้าด้วยคะแนนผสม (LogReg 85% + Keyword/คำพ้อง 15%, fallback L1 centroid) — วัดจริงได้ **89.2%** top-1 หมวดย่อย / **94.5%** top-3 · reload cache กฎ/คำพ้องด้วย `POST /api/v1/cache/reload`, retrain หัว LogReg ด้วย `POST /api/classify/retrain`
  - **Pairwise Scan & Deduplication:** คำนวณ vectorized cosine dot-product แบบ chunked ใน **Python RAM** ร่วมกับกฎตัวเลข `classify_pair` (`src/core/product_identity.py`), Stage-2 `RandomForestClassifier` (16 features จาก `ml_feedback_learning.py`), และแนบผล **AI Agent Judge** จาก `similarity_matches.metadata.agent_judge` (โดยคง `reviewed = false` ไว้ให้คนยืนยัน)
  - **Continuous Learning System:** เรียนรู้คีย์เวิร์ดจากการยืนยันหมวดหมู่ของมนุษย์ (`/api/v1/learn/verify`) และเทรนโมเดล `RandomForestClassifier` ใหม่จากคู่ `NEEDS_JUDGMENT` ที่คนรีวิวแล้ว (`/api/v1/learn/retrain`)

### 4. Database & Storage Layer (Supabase / PostgreSQL 127.0.0.1:54325)
- **Role:** แหล่งความจริงเดียวของข้อมูล (Single Source of Truth - SSOT)
- จัดเก็บ `taxonomy_nodes`, `keyword_rules`, `products` (รวมคอลัมน์หลักฐาน/POS Export: `cost`, `price`, `barcode`, `unit_name`, `vat_flag`, `pos_exported_at`), `similarity_matches` (unordered pair unique index), `review_history`, `imports`, และ `ml_training_history`
- ดัชนีเวกเตอร์ใน `pg_indexes` ใช้ `pgvector` **`HNSW`** (`products_embedding_idx`, `taxonomy_nodes_embedding_idx`, `m=16, ef_construction=64`, Cosine Distance `<=>`)
- จัดเก็บไฟล์นำเข้า (CSV) ใน Storage Bucket `uploads`

### 5. Type System Infrastructure (ADR 0004)
- **Pillar 1:** `types/database.types.ts` สร้างอัตโนมัติจากตาราง PostgreSQL จริง
- **Pillar 2:** `types/fastapi.types.ts` สร้างอัตโนมัติจาก OpenAPI schema ของ FastAPI
- **Central SSOT:** `types/index.ts` รวบรวมและ export types ทั้งหมด ห้ามสร้าง local type interface ซ้ำซ้อน

---

## 🚫 การยกเลิก Supabase Edge Functions และ WebSocket

1. **Edge Functions (Layer 3):** ถูกถอดออกทั้งหมด (Purged ใน commit `c46dcc9f`) และปิด `edge_runtime` ใน `config.toml` เนื่องจากเป็นเพียง proxy ซ้ำซ้อนที่ส่งต่อคำขอเข้า FastAPI
2. **WebSocket (Layer 5):** ถูกถอดออกทั้งหมด (`WS /ws`, `custom_websockets.py`) เนื่องจากระบบ UI ใช้ HTTP Polling / Task Status API แบบ idempotent ที่เสถียรกว่าบน Windows

---

## 🔐 สรุปนโยบายความปลอดภัย (Security Model)

- **Authentication:** โครงการใช้ Single Shared Office Unlock Token ที่สร้างจาก `sha256(INTERNAL_API_SECRET)` ผ่านหน้า `/unlock` (ไม่มีระบบบัญชีผู้ใช้รายบุคคล — `auth.users` มี 0 แถว)
- **Route Guard (`middleware.ts`):** บังคับ cookie สำหรับหน้าเว็บ (ยกเว้น `/unlock`), ทุก non-GET `/api/*` (ยกเว้น `/api/unlock` และ `/api/lock`), และเฉพาะ GET ที่อ่านผ่าน service role ใน `GATED_READ_PATHS` (`/api/settings`, `/api/import/history`, `/api/pos-export`, `/api/recheck`)
- **Known Security Posture (`F-001` & `F-002`):** `GET /api/supabase/*` และ `GET /api/fastapi/*` ผ่าน `middleware.ts` ได้โดยไม่ต้องมี cookie (`F-001`, เปิดอยู่ตามการยอมรับของเจ้าของงานเมื่อใช้ Tunnel) และ FastAPI `:8000` bind `0.0.0.0` โดยไม่มี auth ของตัวเอง (`F-002`) ส่วน RLS policies ใน `public` 42 จาก 56 ข้อที่อ้าง `auth.role()`/`auth.uid()` ไม่สามารถเป็นจริงได้ การเขียนทั้งหมดจึงทำผ่าน Service Role Route ใน Next.js เท่านั้น
