---
name: rules-google-colab
description: |
  กฎการใช้ Google Colab และ colab-mcp สำหรับงานฝึกโมเดลและ OCR ของโปรเจกต์ check-products
  ครอบคลุม Compute Units (CU) gate, Google Drive bridge, ข้อควรระวังของ colab-mcp และกฎก่อนนำโมเดลขึ้นใช้งานจริง
  ใช้เมื่อ: เตรียมหรือรันโน้ตบุ๊กบน Google Colab · เรียก colab-mcp · fine-tune โมเดล embedding · ประมวลผล Batch OCR · อัปเดต model_cache หรือ re-embed หลังเทรน
trigger: model_decision
---

# ☁️ Google Colab & `colab-mcp` Rules (`check-products`)

> บ้านรายละเอียดของ [`AGENTS.md`](../../AGENTS.md) § MCP Tools Available in This Project — ถ้าไฟล์นี้ขัดกับ `AGENTS.md` ให้ถือ `AGENTS.md` เป็นหลัก แล้วแก้ไฟล์นี้ให้ตรง

---

## 1. งานที่เหมาะกับ Colab (และสิ่งที่ไม่ควรทำ)
- **ใช้ Colab สำหรับ:**
  1. Fine-tune โมเดล embedding (`paraphrase-multilingual-MiniLM-L12-v2`, คง **384-dim**) บน GPU T4 / CPU
  2. งาน Batch Product OCR ที่ซิงก์กับ Google Sheets (`D:\ไดรฟ์ของฉัน\รายการสินค้าOCr.gsheet`)
- **ห้ามทำบน Colab:** โฮสต์ API หรือ webhook แบบถาวร เพราะ Colab session ตัดเมื่อ idle หรือครบเวลา

---

## 2. Compute Units (CU) Gate
- ตรวจสอบแพ็กเกจและยอด CU คงเหลือ (**Runtime > View resources**) ก่อนจอง GPU runtime เสมอ:
  - Free Tier (`0 CU`): มีโควตารายวัน (เหมาะกับ CPU script และ T4 รอบสั้น)
  - Pro / PAYG (100 CU): CPU ~`0.07–0.14 CU/hr`, T4 ~`1.58–1.67 CU/hr`, L4 ~`3.00 CU/hr` — **หลีกเลี่ยง A100** (~`10.59 CU/hr`) เพราะเกินความจำเป็นของโปรเจกต์
- หากเชื่อมต่อใหม่แล้ว Colab ตกลงมาเป็น CPU (`CUDA available: False`) ต้องแจ้งผู้ใช้ให้ทราบทันที (CPU ใช้เวลา ~40–45 นาทีสำหรับ fine-tune vs ~1–2 นาทีบน T4)

---

## 3. Google Drive Bridge & Git Hygiene
- ใช้โฟลเดอร์กลาง `D:\ไดรฟ์ของฉัน\colab-check-products\` ↔ `/content/drive/MyDrive/colab-check-products/` สำหรับแลกเปลี่ยน `data/`, `.ipynb` และ `models/`
- **ห้าม commit** ไฟล์ `.ipynb`, ชุดข้อมูล JSON ขนาดใหญ่, `.scratch/` หรือน้ำหนักโมเดลเข้า git เด็ดขาด — คัดลอกโมเดลมาใช้ในเครื่องที่ `model_cache/` เท่านั้น (gitignored)

---

## 4. การเชื่อมต่อ `colab-mcp` และปัญหาที่พบบ่อย
- `colab-mcp` ตั้งค่าไว้ระดับผู้ใช้ ไม่ได้อยู่ใน `.mcp.json` ของรีโป — ทั้งสองเครื่องมือรันคำสั่งเดียวกัน `uvx git+https://github.com/googlecolab/colab-mcp`:
  - Antigravity: `~/.gemini/config/mcp_config.json`
  - Claude Code: `~/.claude.json` (เพิ่ม 30 พ.ย. 2569 ด้วย `claude mcp add --scope user --transport stdio colab-mcp -- uvx git+https://github.com/googlecolab/colab-mcp`) — เซสชันที่เปิดอยู่ก่อนเพิ่มจะไม่เห็นเครื่องมือ ต้องเปิดเซสชันใหม่
- **`open_colab_browser_connection` เปิดแท็บใหม่เสมอ:** เครื่องมือนี้ไม่เกาะแท็บ Colab ที่ผู้ใช้เปิดไว้ก่อนหน้า แต่จะเปิดหน้าต่างใหม่พร้อม `#mcpProxyToken=...&mcpProxyPort=...` แล้วรอ **60 วินาที** ให้กดอนุญาต — หากคืนค่า `EOF` ให้กด **MCP Servers > Refresh** ใน Antigravity หรือเปิดไฟล์ `.ipynb` จาก Google Drive รันเองโดยตรง
- **`drive.mount('/content/drive')` timeout (120 วินาที):** ถ้า pop-up ขออนุญาตถูกเบราว์เซอร์บล็อก เซลล์จะ error `mount failed` — ให้ Mount Drive ผ่านแถบซ้าย **Files (📁) > Mount Drive** ก่อนสั่ง **Runtime > Run all**

---

## 5. กฎ ML และขั้นตอน Deploy ลงระบบจริง
1. **Zero Test-Set Leakage:** ส่งออกชุดข้อมูลฝึกผ่าน `scripts/prepare_colab_finetune_data.py` เท่านั้น (อ้างอิง split `seed=42` จาก `src/utils/legacy_dataset.py` และตัดชื่อ/คู่ที่ชนกับ test set ออกทั้งหมด)
2. **384-dim เท่านั้น:** ห้ามเปลี่ยนมิติเวกเตอร์ออกจาก `384` (`vector(384)`) — ตรวจบังคับใน `src/api/dependencies.py`
3. **เช็กเวอร์ชันไลบรารีกับ `.venv`:** โมเดลที่เซฟจาก Colab (`sentence-transformers >= 5.7` / `transformers >= 5.x`) ต้องทดสอบโหลดออฟไลน์ในเครื่องด้วย `tests/unit/test_embedding_model_loading.py` ก่อนเสมอ
4. **ห้ามผสม Vector Space ใน Supabase:**
   - สำรองและอัปเดต `taxonomy_nodes` ก่อนด้วย `scripts/reembed_taxonomy_nodes.py --mode centroid`
   - สลับกฎเป็น `scripts/mine_keywords_from_legacy.py --source train` แล้ววัดผลด้วย `tests/integration/test_classification_accuracy.py`
   - เมื่อผลชนะ baseline จริง จึงค่อย re-embed สินค้าทั้งหมด (`scripts/reembed_all_products.py`), คืนกฎ `mine_keywords_from_legacy.py --source all`, ตั้ง `EMBEDDING_MODEL_PATH` ใน `taxonomy-app/.env.local` และอัปเดตค่า baseline ตามกฎข้อ 6
