# 🛒 Thai Product Taxonomy Manager & Similarity Checker
*(ระบบจัดการหมวดหมู่สินค้าไทยและตรวจสอบความคล้ายคลึง)*

AI-powered system สำหรับจัดการหมวดหมู่สินค้าไทย (Taxonomy), ตรวจสอบความซ้ำซ้อนของสินค้า (Deduplication), และส่งออกไฟล์นำเข้าเครื่อง POS โดยใช้เทคโนโลยี Hybrid AI (Keyword + Vector Embedding), Numeric Rules, Stage-2 ML และ AI Agent Judge

---

## 🏗️ System Architecture (สถาปัตยกรรมระบบ)

ระบบประกอบด้วย 3 ส่วนหลักที่ทำงานร่วมกัน:

1.  **Frontend & Admin Gateway (Next.js 14 — Port 3000):** UI สำหรับ Import Wizard, จัดการ Taxonomy/Synonyms, Data Quality Center (`Deduplication` / `Verify` / `Recheck` / `Auto-learn` / `POS Export`), AI Brain, และ Settings พร้อม Reverse Proxy (`/api/fastapi/*`, `/api/supabase/*`) และ Service-Role API Routes ที่คุ้มครองด้วย `middleware.ts`
2.  **Supabase Local (Ports 54331 / 54325):**
    *   **PostgreSQL 17 + `pgvector` (`ivfflat`):** แหล่งความจริงเดียว (SSOT) สำหรับสินค้า (`products`), หมวดหมู่ (`taxonomy_nodes`), คู่ซ้ำ (`similarity_matches`), กฎคีย์เวิร์ด (`keyword_rules`), และประวัติการเทรน (`ml_training_history`)
    *   **Storage:** Bucket `uploads` สำหรับเก็บไฟล์นำเข้า (ไม่มี Supabase Edge Functions แล้ว — ถูกลบใน commit `c46dcc9f`)
3.  **FastAPI AI Engine (Port 8000):**
    *   **Classification Model (`EMBEDDING_MODEL_PATH`):** โมเดล 384-dim `model_cache/minilm-thai-products-v1` (fine-tuned) สำหรับจำแนกหมวดหมู่แบบ Hybrid (LogReg 85% + Keyword/คำพ้อง 15%)
    *   **Dedup Model (`DEDUP_EMBEDDING_MODEL_PATH`):** โมเดล 384-dim `paraphrase-multilingual-MiniLM-L12-v2` คำนวณ cosine similarity ใน Python RAM ร่วมกับกฎตัวเลข (`classify_pair`), Stage-2 `RandomForestClassifier` (16 features), และผลตัดสินจาก AI Agent Judge (`reviewed=false`, `metadata.agent_judge`)

---

## 🚀 Quick Start (การเริ่มต้นใช้งานอย่างรวดเร็ว)

### 1. ติดตั้ง Dependencies
```bash
# ติดตั้ง Python dependencies (สำหรับ AI Engine — ใช้ .venv ของโปรเจกต์)
pip install -r requirements.txt

# ติดตั้ง Node.js dependencies (สำหรับ UI)
cd taxonomy-app
npm install
```

### 2. รันระบบ (Local Development)
1.  **Start Supabase:** `npx supabase start` (ใน `taxonomy-app/`)
2.  **Start AI Engine:** `.venv\Scripts\python.exe -m uvicorn src.api.api_server:app --host 127.0.0.1 --port 8000` (รันที่ port 8000)
3.  **Start Frontend:** `cd taxonomy-app; npm run dev` (รันที่ port 3000)

---

## 📊 AI Capabilities (ขีดความสามารถของ AI)

*   **Hybrid Classification:** ผสมผสานหัว Logistic Regression บน embedding 384-dim (85%) กับ Keyword/คำพ้องที่ล้างแล้ว (15%) เพื่อความแม่นยำสูงสุด
*   **Accuracy:** วัดจริงได้ **89.2%** top-1 หมวดย่อย (`531/595`, test set ที่กันไว้ 595 รายการ, 9 ธ.ค. 2026) · top-3 **94.5%** (`562/595`) · หมวดหลัก **91.9%** (`547/595`) — ขึ้นจาก 82.2%, 72.3% และ 25.5% ดู `tests/integration/test_classification_accuracy.py`
*   **Deduplication Pipeline:** Vector cosine similarity ใน Python RAM + กฎแยกตัวเลข SKU (`src/core/product_identity.py`) + Stage-2 `RandomForestClassifier` (16 features) + AI Agent Judge (`metadata.agent_judge`)
*   **Thai Text Processing:** รองรับการ Normalize ชื่อสินค้าไทย (`ThaiTextProcessor` — ลบสระลอย, แปลงเลขไทย, ล้างคำขยะ)
*   **Testing:** Backend ใช้ `pytest`, Frontend ใช้ `jest` + `tsc --noEmit` + **Playwright** E2E (`taxonomy-app/e2e/`)

---

## 📁 Project Structure (โครงสร้างโปรเจกต์)

*   `/taxonomy-app`: ระบบ Frontend (Next.js 14), API Routes, Supabase Config & Migrations (`/taxonomy-app/supabase`), และ Playwright E2E (`/taxonomy-app/e2e`)
*   `/src/api`: FastAPI AI Engine (`api_server.py`, `routers/`)
*   `/src/core`: Core AI Logic (`fresh_implementations.py`, `product_identity.py`, `models.py`)
*   `/src/services`: ML Feedback Learning (`ml_feedback_learning.py`)
*   `/docs`: เอกสารประกอบโปรเจกต์ฉบับเต็ม

---

## 🛠️ Dashboard & URLs

| Service | URL | Description |
|---------|-----|-------------|
| **Web UI** | `http://localhost:3000` | หน้าจอหลักสำหรับใช้งานระบบ (ฝั่ง browser ต้องใช้ `localhost` ไม่ใช่ `127.0.0.1` — ดู [AGENTS.md](AGENTS.md#windows--powershell)) |
| **AI Engine** | `http://127.0.0.1:8000` | FastAPI REST API สำหรับ Classification, Embeddings, Dedup และ ML Retrain |
| **Supabase Studio** | `http://127.0.0.1:54323` | จัดการฐานข้อมูล PostgreSQL, Storage และ Migrations |
| **Supabase API** | `http://127.0.0.1:54331` | REST API Gateway (ใช้โดย Backend/Scripts) |

---

## 📚 Documentation (เอกสารเพิ่มเติม)

*   [📂 เอกสารทั้งหมด (Documentation Index)](docs/INDEX.md) — จุดเริ่มต้นสำหรับเอกสารเชิงลึกทุกประเภท
*   [⚖️ Project Constitution (AGENTS.md)](AGENTS.md) — กฎของโปรเจกต์ทั้งหมดอยู่ที่นี่ที่เดียว
