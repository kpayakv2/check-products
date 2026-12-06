# Product Similarity Checker - Documentation

ยินดีต้อนรับสู่ศูนย์รวมเอกสารของโปรเจกต์ **Thai Product Taxonomy Manager & Similarity Checker** ระบบจำแนกหมวดหมู่สินค้าไทยด้วย AI

## 📚 โครงสร้างเอกสาร

### 📌 สถานะปัจจุบัน
- **[Current Status](CURRENT_STATUS.md)** - บันทึกความคืบหน้ารายเซสชัน ตัวเลขที่วัดได้จริง และงานที่ค้างอยู่ — **อ่านไฟล์นี้ก่อนเริ่มงานใหม่**

### 🚀 [User Guides](guides/)
- **[Product Requirements Document](PRD.md)** - เอกสารความต้องการระบบของโปรเจกต์
- **[Quick Start Guide](guides/quick-start.md)** - เริ่มต้นติดตั้งและใช้งานระบบ Modern Stack (Next.js + Supabase)
- **[Human Feedback System](guides/human-feedback.md)** - คู่มือการใช้งานระบบ Review และการให้ Feedback กับ AI
- **[Clean PC Dev Guidelines](guides/ENVIRONMENT_SETUP.md)** - แนวทางปฏิบัติและวิธีบำรุงรักษาสภาพแวดล้อมไม่ให้เครื่องรก

### 🔧 [API Documentation](api/)
- **[API Reference](api/api-reference.md)** - รายละเอียด API Endpoints ทั้ง FastAPI AI Engine และ Next.js API Routes (ไม่มี Supabase Edge Functions แล้ว)
- **[API Architecture](api/API_ARCHITECTURE.md)** - สถาปัตยกรรมการเชื่อมต่อระหว่าง Service ต่างๆ

### 👩‍💻 [Development](development/)
- **[Architecture Overview](development/architecture.md)** - รายละเอียดโครงสร้างโมดูลและ Data Pipeline *(เอกสารเก่า — สถาปัตยกรรมปัจจุบันดูที่ [API_ARCHITECTURE.md](api/API_ARCHITECTURE.md))*
- **[Text Preprocessing](development/text-preprocessing.md)** - ขั้นตอนการทำความสะอาดชื่อสินค้าภาษาไทย
- **[Contributing Guide](development/contributing.md)** - แนวทางการพัฒนาและส่งต่องาน

### 📊 [Reports & Analysis](reports/)
- **[Test Results Summary](reports/test-results-summary.md)** - รายงานผลทดสอบในอดีต (เมษายน 2026) *(ค่าวัดจริงล่าสุดดูที่ [`CURRENT_STATUS.md`](CURRENT_STATUS.md))*
- **[Sentence Transformer Analysis](reports/sentence-transformer-analysis.md)** - วิเคราะห์โมเดลเบื้องต้นในอดีต *(ผลการเทรนโมเดล 384-dim ปัจจุบันดูที่ [`CURRENT_STATUS.md`](CURRENT_STATUS.md))*

---

## 🎯 **การนำทางด่วน (Quick Navigation)**

### **สำหรับผู้ใช้งานทั่วไป:**
1. เริ่มต้นที่ [`README.md`](../README.md) เพื่อทำความเข้าใจภาพรวม
2. ทำตามขั้นตอนใน [`Quick Start Guide`](guides/quick-start.md)
3. เข้าใช้งานระบบผ่านหน้าจอ [http://localhost:3000](http://localhost:3000)

### **สำหรับนักพัฒนา:**
1. ศึกษา [`API Architecture`](api/API_ARCHITECTURE.md) และ [`CURRENT_STATUS.md`](CURRENT_STATUS.md)
2. ตรวจสอบกฎของโปรเจกต์ใน [`AGENTS.md`](../AGENTS.md) — ไฟล์กฎกลางเพียงไฟล์เดียว (`CLAUDE.md` import `@AGENTS.md`, ยกเลิก `GEMINI.md` แล้ว)

---

## 🔄 **Document Status**

### **✅ ปรับปรุงล่าสุด (ธันวาคม 2569):**
- 🎯 เอกสารหลักสอดคล้องกับสถาปัตยกรรมปัจจุบัน **Next.js 14 + FastAPI v5 + Supabase Local** (ไม่มี Edge Functions/WebSocket แล้ว)
- 📋 ตัวเลขความแม่นยำวัดจริงปัจจุบัน (**82.2%** top-1 Hybrid 60/40) และเกณฑ์ไม่ regress อยู่ที่ [`AGENTS.md`](../AGENTS.md) กฎเหล็กข้อ 6 และ [`CURRENT_STATUS.md`](CURRENT_STATUS.md) — ไม่ใช่ "72%" คงที่แบบที่เคยเขียนไว้ในเอกสารเก่า
- ⚖️ กฎระบบทั้งหมดรวมศูนย์ไว้ที่ [`AGENTS.md`](../AGENTS.md) (ดู [ADR 0001](adr/0001-single-canonical-rule-file.md))

---
