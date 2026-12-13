# 📊 Current Project Status (Compact Context)
*Last Updated: 2026-12-13*

## 🎯 Current Focus
- **งานจริงของระบบ:** รับไฟล์รายการสินค้าใหม่ → เทียบกับสินค้าในสตอก 3,103 รายการ → **เอาเฉพาะตัวที่ยังไม่เคยมี**
- สินค้าเก่า 3,103 รายการที่คนจัดหมวดไว้ = ข้อมูลตั้งต้นให้ ML ฝึกทั้งการจัดหมวดและการตรวจซ้ำ
- ในสตอกเองก็ยังมีของซ้ำอยู่ การเก็บกวาดสตอกจึงป้อนข้อมูลฝึกให้ ML ไปในตัว — สองงานนี้เป็นวงจรเดียวกัน
- User Workflow: **Import (Wizard) → Dedup → Review (Verify/Recheck) → AI Learns → Better Dedup**

## 📈 ตัวเลขที่วัดได้จริง (2026-12-09)
| ตัวชี้วัด | ค่า |
|---|---|
| accuracy การจัดหมวด Hybrid (`LogReg 85% + Cleaned KW/Synonym 15%`, top-1 หมวดย่อย) | **89.2%** (`531/595`) วัดจาก test set 595 รายการที่กันไว้แบบ zero leakage (ขึ้นจาก 82.2% [2026-11-30] และ 72.3% [2026-08-26] · top-3 **94.5%** `562/595` · หมวดหลัก **91.9%** `547/595`) |
| AI ตรวจซ้ำหมวดเก่าแล้วเห็นตรงกับคน | 79.5% (เหลือให้คนดู 635 รายการ) |
| ไฟล์สินค้าใหม่ 405 รายการ | มีในสตอกแล้ว 37 / ก้ำกึ่ง 146-147 / **ของใหม่ 221-222** (wizard ขั้นจัดหมวดตอนนี้ทำเฉพาะกลุ่มนี้แล้ว ไม่ทำทั้ง 405) |

> ⚠️ ตัวเลข "72%" ที่เคยอ้างในเอกสารเก่า**ไม่เคยถูกวัดจริง** มาจาก `tests/benchmark_similarity.py` ที่ print ค่า hardcode (ลบไฟล์นั้นแล้ว) ตัวเลขข้างบนมาจาก `tests/integration/test_classification_accuracy.py` ที่วัดของจริง

---

## ✅ Session 13 ธ.ค. 2569 (รอบสิบสาม) — `/scan-internal` เลิกบอกว่าใช้ระบบสำรองตอนสแกนไม่เจอคู่ (branch `claude/scan-internal-false-fallback`)

- **ก่อนแก้ (เจอในรอบสิบสอง):** ใน `run_scan_task_background` เงื่อนไข `ml_system and is_trained and open_candidates` มี `else` ก้อนเดียวที่ตั้ง `fallback_active=true` · โมเดลพร้อมแต่ไม่มีคู่ให้ประเมิน (ไม่มีคู่ถึงเกณฑ์ หรือทุกคู่ถูกคน/กฎตัดสินแล้ว) จึงตกลงไปที่ `else` และหน้าตรวจซ้ำขึ้นกล่อง "ระบบ AI ไม่พร้อมใช้งาน" ทั้งที่โมเดลทำงานปกติ แทนที่จะบอกว่าไม่พบของซ้ำ
- **แก้:** แยก `ml_ready` ออกจาก "มีคู่หรือไม่" · ไม่มีคู่ + โมเดลพร้อม → `false` ไม่มีคำเตือน · ไม่มีคู่ + โมเดลใช้ไม่ได้ → ยัง `true` พร้อมเหตุผล (ธงบอกสถานะโมเดล ความหมายเดียวกับ `/import-dedup`) · log warning ตอนใช้ระบบสำรองเฉพาะเมื่อมีคู่ถูกประเมินด้วยระบบสำรองจริง · หน้า DeduplicationTab ไม่ต้องแก้ มันขึ้นกล่องตามธงอยู่แล้ว
- **เทสต์:** `tests/unit/test_scan_fallback_flag_only_when_model_unusable.py` 4 ข้อ (โมเดลพร้อม+ไม่มีคู่ถึงเกณฑ์ / โมเดลพร้อม+ทุกคู่ตัดสินแล้ว ล้มก่อนแก้ทั้งสองข้อ · โมเดลใช้ไม่ได้ทั้งมีและไม่มีคู่ยังได้ `true`) · jest `deduplication-tab-no-pairs.test.tsx` 2 ข้อล็อกสัญญาฝั่งหน้า (ไม่ใช่เทสต์ที่ล้มก่อนแก้ — ฝั่งหน้าไม่ได้ผิด)
- **ผล:** pytest 392 ผ่าน / 2 ข้าม · accuracy 89.2% / 94.5% / 91.9% เท่า baseline · jest 419/419 (3 suite `integration/` ล้มตามเดิม) · tsc ผ่าน · e2e `dedup-scan.spec.ts` 4/4 (ข้อแรกล้มรอบแรกด้วย `ChunkLoadError: Loading chunk app/layout failed` ตอน dev server เพิ่งคอมไพล์หน้า รันซ้ำผ่าน) · รันเฉพาะ spec นี้ ไม่ได้รัน e2e ทั้งชุด · ไม่มีแถว `E2E%` ค้าง · วิธีรันใน worktree เหมือนรอบสิบสอง (FastAPI `:8010`, Next.js `:3200`)

## ✅ Session 13 ธ.ค. 2569 (รอบสิบสอง) — `/import-dedup` บอกว่าใช้ระบบสำรองแทน ML + แถบเตือนใน Import Wizard (branch `claude/import-dedup-fallback-flag-f25043`)

- **ก่อนแก้:** `/import-dedup` คืน `List[ProductMatchResult]` เปล่า ไม่มีที่ใส่ธง ถ้าโมเดล ML ตรวจซ้ำไม่พร้อม (ยังไม่เทรน / โหลดไม่ขึ้น / พังตอนประเมิน) ทุกคู่ได้คะแนนจากความคล้ายของชื่ออย่างเดียว แต่ wizard ไม่รู้ และคนก็ไม่รู้ (ปิดข้อ "ยังเปิด" ของรอบเก้า) · `/scan-internal` ใส่ `str(e)` ลง `system_warnings` ตอน ML พัง ซึ่งขัด API Contract
- **รูปแบบใหม่:** `{results, fallback_active, system_warnings}` (`ImportDeduplicationResponse`) แบบเดียวกับ `ScanInternalResponse` · เลือกห่อแทน header หรือฟิลด์ต่อคู่ เพราะผู้เรียกมีแค่ `DeduplicationStep.tsx` กับเทสต์ในรีโป (`scripts/` ไม่มีใครเรียก) แก้ได้ครบใน change เดียว และธงต้องอยู่ใน OpenAPI ให้ `gen:types` เห็น · ธงบอกสถานะโมเดล จึงเป็น `true` แม้ทุกรายการจับคู่ด้วยบาร์โค้ดจนไม่มีคู่ให้ ML ดู
- **ข้อความ:** `ML_NOT_READY_WARNING` / `ML_CRASH_WARNING` + `ml_not_ready_warnings()` ใน `internal_match.py` ใช้ร่วมสองเส้น (ข้อความไม่พร้อมของ `/scan-internal` เปลี่ยนจาก "AI Model ยังไม่พร้อมใช้งาน … (Cosine Similarity)" เป็นภาษาไทยทั้งประโยค) · เหตุจริงอยู่ใน `logger.exception`
- **Wizard:** `DeduplicationStep.tsx` อ่านซองใหม่ (`parseDedupResponse` — ผลที่ไม่มี `results` เป็น list ถือว่าพัง ไม่เดา) และแสดงแถบเตือน `role="alert"` "ตรวจซ้ำรอบนี้ไม่ได้ใช้โมเดล ML" พร้อมรายการ `system_warnings` บนหน้า ไม่ใช่ toast · ส่วนที่แตะเลิกใช้ `any` (`ProductMatchResult` จาก `types/`) · `ImportDeduplicationResponse` ใน `types/index.ts` · `fastapi.types.ts` gen ใหม่ (DB pillar ไม่เปลี่ยน)
- **เทสต์ (เขียนก่อน ล้มก่อนแก้):** `tests/unit/test_import_dedup_fallback_flag.py` 7 ข้อ (ไม่เทรน / มี `load_error` / ไม่มี ML system / ML พังแล้วไม่หลุด exception text / โมเดลพร้อม = `false` / ผลว่างได้ซองเดียวกัน / `/scan-internal` ไม่หลุด `str(e)`) · เทสต์เดิม 5 ไฟล์อ่าน `.results` · jest `DeduplicationStep.test.tsx` +3 (แถบเตือนพร้อมเหตุผล / โมเดลพร้อมไม่มีแถบ / รูปแบบเก่าขึ้นว่าระบบไม่พร้อม — ล้ม 10/16 ก่อนแก้)
- **ผล:** pytest 388 ผ่าน / 2 skip · accuracy 89.2% / 94.5% / 91.9% เท่า baseline · jest 417/417 (3 suite `integration/` ล้มตามเดิม) · tsc ผ่าน · e2e `import-*.spec.ts` 6/6 (`import-category-auto-approve` ล้มรอบแรกตอนรอช่องอัปโหลดบนหน้าที่เพิ่งคอมไพล์ รันซ้ำผ่าน) · ยิงสดด้วยโมเดลจริง: `fallback_active: false`, `system_warnings: []` · ดูแถบเตือนด้วย spec ชั่วคราวที่ mock เฉพาะ `/import-dedup` (ไม่ commit): ไม่ล้นที่ 375px ไม่มี console error สระไทยไม่ขาด · ไม่มีแถว `E2E%` ค้าง
- **รันใน worktree:** pytest integration ฮาร์ดโค้ด `:8000` ซึ่งเป็นโค้ดของ checkout อื่น จึงเปิด FastAPI ของ worktree ที่ `:8010` แล้วชี้เทสต์ไปชั่วคราว (คืนค่าแล้ว) · `gen:types` ฮาร์ดโค้ด `:8000` เหมือนกัน รัน `openapi-typescript` ตรงไปที่ `:8010` แทน · e2e ใช้ `next dev -p 3200` + `FASTAPI_URL=http://127.0.0.1:8010`
- **เจอระหว่างทาง (แก้แล้วในรอบสิบสาม):** `/scan-internal` ตั้ง `fallback_active=true` เมื่อโมเดลพร้อมแต่ไม่มีคู่ให้ประเมิน (`else` ครอบทั้งกรณี "ไม่มีโมเดล" และ "ไม่มีคู่") หน้าตรวจซ้ำจึงอาจขึ้นกล่อง "ระบบ AI ไม่พร้อมใช้งาน" ผิดๆ ตอนสแกนไม่เจออะไร

## ✅ Session 12 ธ.ค. 2569 (รอบสิบเอ็ด) — เอาปุ่มที่กดได้แต่ไม่มีผลออก (branch `claude/dead-controls-2-87ef9d`)

- **แท็บ "ค่าระบบ" ใน /settings — ลบทั้งแท็บพร้อม `GET/PUT /api/settings`:** บันทึกลงแถว JSONB แถวเดียวใน `system_settings` (`setting_key IS NULL`) ได้จริง แต่ไม่มีใครอ่านกลับ — grep ทั้ง `src/`, `scripts/`, `app/api`, `utils`, Edge Functions เจอแค่ route นี้กับหน้า settings · โมเดลจริงมาจาก `EMBEDDING_MODEL_PATH` (fine-tuned `minilm-thai-products-v1`) ค่าเริ่มต้นบนจอจึงผิดอยู่แล้ว และตัวเลือก "Multilingual E5 Large" เป็น 1024 มิติ ขัดกฎ 384 · ลบ `readSettingsRow`/`writeSettingsRow` ใน `utils/admin-db.ts` และ interface `SystemSettings` · ไฟล์ส่งออก JSON ไม่มี `systemSettings` แล้ว · **ไม่ได้แตะแถวในฐานข้อมูล** (`SystemSettingRow` ที่ gen มายังอยู่เพราะตารางยังอยู่)
- **หน้า /import:** การ์ด "ไฟล์ที่เคยอัปโหลด" เป็นปุ่มที่เปิด wizard โหมด "ใช้ไฟล์ที่เคยอัปโหลดไว้" (`WizardTab` รับ `initialMode`) · ลบการ์ด "แม่แบบไฟล์ CSV" (ไม่มีไฟล์แม่แบบที่ไหน — `public/sample/` มีแค่รายชื่อสินค้าอิเล็กทรอนิกส์ตัวอย่างไม่มี header และไม่มีโค้ดใช้) และ "นำเข้าแบบเร็ว" (ไม่มีทางข้ามขั้นรีวิว และขัดมติที่ให้คนดูรายการที่เครื่องไม่แน่ใจ)
- **`components/Search/HybridSearch.tsx` ลบแล้ว:** ไม่มีใครเรียก ไม่ได้ fetch อะไร (รอบก่อนเก็บไว้เพราะรอตัวตั้งค่า `hybridSearchEnabled` ซึ่งลบไปพร้อมแท็บค่าระบบ) · เอาออกจาก `SKIP_FILES` ของ `thai-copy.test.ts` (ลบ `SKIP_FILES` ทิ้งทั้งก้อน) และตัดคำที่ไม่มีบนจอแล้วออกจาก allowlist (OpenAI, Hugging Face, E5, MiniLM, Ada, V2, Gemini…) · เอกสาร 3 ไฟล์ที่ลิสต์ไว้แก้ตาม
- **เอกสาร:** `api-reference.md` + `app/README.md` ลบแถว `/api/settings` · `API_ARCHITECTURE.md` บรรทัด Route Guard ยังอ้าง `GATED_READ_PATHS` ที่ไม่มีแล้ว → แก้เป็น "ทุก `/api/*` ทั้ง GET และ non-GET"
- **เทสต์ (เขียนก่อน ล้มก่อนแก้ 6 ข้อ):** `__tests__/app/import.test.tsx` (การ์ดเปิด wizard โหมดถูก + ไม่มีการ์ดหลอก) · `WizardTab.test.tsx` (`initialMode`) · `settings-and-synonyms.test.tsx` (ไม่มีแท็บค่าระบบ ไม่เรียก `/api/settings` และไม่มีไฟล์ route ค้าง) · `thai-copy.test.ts` ล้มที่ HybridSearch 8 บรรทัดจนลบไฟล์ · e2e ใหม่ `e2e/import-dashboard.spec.ts` (อ่านอย่างเดียว) · jest 397/397 (3 suite `integration/` ล้มตามเดิม) · tsc ผ่าน · Playwright `settings-rules` + `mobile-layout` + `import-to-pos` + `import-category-auto-approve` + `import-review-feedback` + `accessibility` + `design-system` + `recheck-legacy` 79/79 + `import-dashboard` 2/2 · ไม่มีแถว `E2E%` ค้างใน products / keyword_rules / imports
- **รัน jest ใน worktree นี้:** path มี `check-products\.claude` ซึ่ง jest บน Windows อ่าน `\.` เป็น escape ของ glob → `testMatch` ไม่เจอไฟล์เลย ต้องรัน `npx jest --ci --testMatch '**/__tests__/**/*.test.{ts,tsx}'` · e2e ต้องใช้ dev server ของ worktree เอง (พอร์ต 3000 เป็นของ checkout อื่น) จึงรันผ่าน config ชั่วคราวบนพอร์ต 3005 ที่ไม่ได้ commit

## ✅ Session 12 ธ.ค. 2569 (รอบสิบ) — ลบหมวดที่ยังมีสินค้าตอบ 409 พร้อมจำนวน (branch `claude/taxonomy-delete-409-87ebad`)

- **ก่อนแก้:** ลบหมวดที่ยังมีสินค้า (ในหมวดนั้นหรือหมวดย่อยที่ cascade ไปถึง) ได้ 500 "Database constraint violation" ซึ่งคนในออฟฟิศทำอะไรต่อไม่ได้ · FK แบบ NO ACTION บน `taxonomy_nodes` มีสามตัว: `products.category_id`, `regex_rules.category_id`, `review_history.{old,new}_category_id` (ตรวจจาก `pg_constraint` วันนี้)
- **แก้:** `DELETE /api/taxonomy/[id]` จับ 23503 แล้วนับแถวที่ขวางทั้งต้นไม้ย่อย (`countCategoryBlockers` / `categorySubtreeIds` ใน `utils/admin-db.ts`) ตอบ 409 "หมวดนี้ยังมีสินค้า N รายการ (รวมหมวดย่อย) ย้ายสินค้าออกก่อนจึงจะลบได้" (+ ข้อความของ regex_rules / review_history) — นับหลังถูกปฏิเสธ ไม่เช็กก่อน จึงไม่แข่งกับคนที่ย้ายสินค้าเข้ามา · `withErrorHandling` แปลง 23503 ทั่วไปเป็น 409 (ยังถูกอ้างถึง) / 400 (ชี้ไปหาสิ่งที่ไม่มี) แทน 500 · หน้า `/taxonomy` แสดง `error` เป็น toast อยู่แล้ว ไม่ต้องแก้หน้า
- **เทสต์:** `__tests__/api/taxonomy/delete-conflict.test.ts` (6) + `__tests__/utils/error-handler.test.ts` (3) — ล้ม 7/9 ก่อนแก้ (ได้ 500) · jest 413/413 (เหลือ 3 integration suite ที่รู้อยู่แล้ว) · tsc ผ่าน · e2e `taxonomy-tree.spec.ts` 2/2 บนเซิร์ฟเวอร์ของ worktree (spec ใหม่ seed หมวดแม่+หมวดย่อย+สินค้า `E2E_TMP_` ลบแล้วได้ toast) — spec เดียวกันยิงใส่เซิร์ฟเวอร์ที่ยังไม่มีการแก้ได้ 500 ตามคาด · ไม่มีแถว `E2E%` ค้าง
- **รีวิว PR #41 (13 ธ.ค.):** `isStillReferenced` / `statusForError` รับ `unknown` แทน `any` · `categorySubtreeIds` ดึง `taxonomy_nodes` ทีละหน้า (`.range()` ขนาด 1000 = `max_rows`) จนหมด เดิมเกิน 1000 หมวดแล้วหมวดย่อยหล่นหาย นับสินค้าไม่ครบ — เทสต์ใหม่จำลอง 1,203 แถวที่หลานอยู่หน้าสอง (ล้มกับโค้ดเดิม) · jest 414/414 · tsc ผ่าน · e2e taxonomy 2/2 · ไม่มีแถว `E2E%` ค้าง
- **กับดัก worktree:** path ที่มีโฟลเดอร์ `.claude` ทำให้ jest หาเทสต์ไม่เจอเลย (`replacePathSepForGlob` เก็บ `\` หน้า `.` ไว้เป็น escape) — รันด้วย `--testMatch "**/__tests__/**/*.{js,jsx,ts,tsx}"` และ `--testPathIgnorePatterns "[\\/]e2e[\\/]" ...` แทน

## ✅ Session 12 ธ.ค. 2569 (รอบเก้า) — โมเดล ML ตรวจซ้ำใช้งานได้จริง + ปิดช่องพังเงียบที่เหลือ (branch `claude/dedup-ml-model-01bf57`)

- **ตรวจซ้ำว่าโมเดลยังพังเงียบไหม (บันทึก 10 ธ.ค. ว่า pickle ขาด `_word_processor`):** ไม่พังแล้ว — `3a3e1665` (10 ธ.ค.) เลิกเก็บ `FeatureExtractor` ทั้งก้อนและเทรนใหม่แล้ว · โหลด `model_cache/feedback_model.joblib` แบบเซิร์ฟเวอร์: `feature_version` 2 = โค้ด, ไม่มี `InconsistentVersionWarning` (sklearn 1.9.0), ทายคู่จริงได้ · `/api/v1/health` `ml_dedup_model: operational` · `/api/v1/learn/status` is_trained=true (332 ตัวอย่าง) · สแกนสด `/api/v1/match/scan-internal` ที่ 0.90: 3,058 สินค้า, 317 คู่, **`fallback_active: false`**, `system_warnings: []`, ML ติดป้าย "อาจแตกต่าง" 266 คู่
- **ช่องเงียบที่ยังเหลือ (แก้แล้ว):** ถ้า `joblib.load` พังเอง (ไฟล์เสีย / sklearn คนละรุ่น) `ContinuousLearningSystem` แค่ log warning แล้ว `load_error` เป็น `None` → `/health` บอกแค่ "ยังไม่ได้เทรน" · ตอนนี้ตั้ง `load_error = "โหลดไฟล์โมเดลไม่ขึ้น (<ชนิด error>) ต้องเทรนใหม่"` + `logger.exception` · สแกนที่ตกไประบบสำรองใส่ `load_error` ลง `system_warnings` (กล่อง "ระบบ AI ไม่พร้อมใช้งาน" บอกเหตุ) และ log warning · `/import-dedup` ที่ไม่มี ML เปลี่ยนจาก log info เป็น warning พร้อมเหตุ
- **เทสต์:** `tests/unit/test_dedup_model_load_failure_is_loud.py` (2 ข้อ ล้มก่อนแก้) · pytest เต็ม ก่อน 376 ผ่าน / 1 ล้ม → หลัง 378 ผ่าน / 1 ล้ม — ข้อที่ล้มคือ `tests/performance/test_model_cache.py` เพราะ worktree ไม่มี `model_cache/` (ล้มเหมือนกันก่อนแก้) · accuracy 89.2% / 94.5% / 91.9% เท่า baseline
- **ยังเปิด (ปิดแล้วในรอบสิบสอง):** `/import-dedup` ไม่มีธงระดับ response ว่าตกไประบบสำรอง (คืน `List[ProductMatchResult]`) — ปลอดภัยเพราะ `mlAutoNew` เป็น false เสมอเมื่อไม่มี ML แต่ wizard ไม่รู้ว่า ML ไม่ได้ทำงาน ต้องเปลี่ยนรูป response จึงไม่ได้ทำรอบนี้

## ✅ Session 12 ธ.ค. 2569 (รอบแปด) — ข้อความบนจอเป็นภาษาไทย (branch `ui/in-app-confirm`)

- **ก่อนแก้:** หัวข้อ ปุ่ม ป้าย และ toast เป็นภาษาอังกฤษราว 260 บรรทัด (`Workspace Portability`, `Commit Infrastructure`, `Neural Optimized`, `Generate Ruleset Snapshot` …) และมีวงเล็บอังกฤษซ้ำความไทย ("ตรวจสอบแล้ว (Verified)") · เมนูซ้ายมีชื่ออังกฤษซ้อนชื่อไทย + คำอธิบายอังกฤษตัวพิมพ์ใหญ่ · หน้าจับคู่คอลัมน์เขียนว่า "ไฟล์ของพี่กานครับ"
- **แก้:** ทุกหน้าเป็นไทย เก็บคำที่ออฟฟิศใช้จริง (SKU, POS, AI, ML, CSV, Regex, VAT, THB) · เรียกแท็บด้วยชื่อที่โชว์จริง ("แท็บตรวจหมวดหมู่ ในศูนย์ตรวจสอบข้อมูล" แทน "หน้า Data Quality → Verify") · ข้อความไทยที่เคยใส่ `uppercase tracking-widest` (ตัวห่างจนอ่านยาก) เปลี่ยนเป็น `thai-text` ขนาด `text-sm` · `match_type` ของกฎคำสำคัญแสดงเป็นไทย (`contains` → "มีคำนี้อยู่ในชื่อ", `auto_learned`, `mined_legacy`) · ตัดคำลงท้าย "ครับ" และชื่อคนออก
- **เจอระหว่างทาง:** ตัวเลือกโมเดลใน /settings → ค่าระบบ เขียนป้ายว่า "OpenAI Ada-V2" แต่ค่าที่เก็บคือ `paraphrase-multilingual-MiniLM-L12-v2` → แก้ป้ายให้ตรง · ค่าในแท็บค่าระบบทั้งแท็บ (วิธีค้นหา, โมเดล, ผู้ให้บริการ) บันทึกได้แต่ไม่มีโค้ดไหนอ่านไปใช้ (grep `embeddingModel`/`searchStrategy` เจอแค่หน้า settings กับ type) — ยังไม่ได้ตัด · การ์ด "ไฟล์ที่เคยอัปโหลด / แม่แบบไฟล์ CSV / นำเข้าแบบเร็ว" ในหน้านำเข้ามี hover แต่กดไม่ได้
- **เทสต์:** `__tests__/design/thai-copy.test.ts` อ่าน `.tsx` ด้วย TypeScript parser เก็บข้อความที่คนเห็น (JSX text, `title/placeholder/aria-label/label/description…`, toast) แล้วล้มเมื่อมีคำอังกฤษนอกรายการที่อนุญาต (ล้ม 262 บรรทัดก่อนแก้) + ล้มเมื่อมี "พี่/ครับ/ค่ะ" · selector ใน jest/e2e ที่ผูกกับคำอังกฤษเปลี่ยนตาม (`/keyword/i` → `/กฎคำสำคัญ/`, `New Import Batch` → `นำเข้าไฟล์ใหม่`, `Create/Commit Node`, `Scanning Report`, `Proceed to Audit`, `Step 3 of 5` …) · jest 403/403 · tsc ผ่าน
- **ตัวอักษรไทย 12px:** ป้ายที่เคยเป็นอังกฤษ `text-xs` พอเป็นไทยแล้ว touch audit ที่ 375px ล้ม 3 หน้า (/products, /taxonomy, /settings — "ปฏิเสธ / ซ้ำ", "เปิดใช้", ชื่อแท็บ settings ฯลฯ) → ทุกบรรทัดที่มีไทยใน `text-xs` ของไฟล์ที่แตะรอบนี้เป็น `text-sm` และตัด `uppercase tracking-*` (34 จุด รวมวิซาร์ดนำเข้าที่ audit ไม่ได้เดินถึง) · Playwright เต็มชุดก่อนแก้ 89/92 (ล้มแค่ 3 ข้อนี้) หลังแก้ mobile-layout + design-system + accessibility + settings-rules + synonym-management + taxonomy-tree 79/79 · ไม่มีแถว `E2E%` ค้างในฐานข้อมูล

## ✅ Session 12 ธ.ค. 2569 (รอบเจ็ด) — พื้นทึบแทนกระจกฝ้า + ไอคอนแทนอีโมจิ (branch `ui/in-app-confirm`)

- **กระจกฝ้า:** `.premium-card` เป็น `bg-white/70 backdrop-blur-md border-white/40` ใช้ ~34 จุด + `backdrop-blur` อีก 19 จุด (การ์ด, หัวหน้า, หน้า error, แผงมืดของวิซาร์ดนำเข้า) และวงเบลอตกแต่ง (`absolute … rounded-full blur-[100px]`) 48 วง · **แก้:** `.premium-card` พื้นขาวทึบ ขอบ `slate-200` · `bg-white/40–90` บนพื้นสว่าง → `bg-white`, ขอบ `border-white` ของการ์ดพวกนั้น → `slate-200` · ลบ `backdrop-blur` ทุกจุดยกเว้นฉากหลังของหน้าต่างป๊อปอัป/เมนูมือถือ (`fixed inset-0`) · ลบวงเบลอตกแต่งทั้งหมด · ลบ `.glass-effect`, `.text-gradient`, `.gradient-bg` ที่ไม่มีใครใช้
- **อีโมจิ 22 บรรทัด:** ตัวกรองสถานะใน `/products` (🟡🔵🟢🔴 ใน `<option>` — ใส่ไอคอนไม่ได้ ตัดทิ้ง) · ป้าย AI/ML ในตรวจซ้ำ (🤖✓🔍⚠️💡 → `BotIcon`/`CheckIcon`/`HelpCircleIcon`/`AlertTriangle`/`LightbulbIcon` ผ่าน `VerdictLabel.icon`, ป้ายในโหมดตรวจทีละคู่ใช้ `agentLabelOf` ตัวเดียวกัน) · ปุ่มตัดสิน 👈🛡️👉 → ลูกศร/โล่ · หน้านำเข้า 📊📂✅❌⚠️ → ตัดหรือ `AlertTriangleIcon` · ไอคอนทุกตัว `aria-hidden`
- **เทสต์:** `__tests__/design/no-emoji.test.ts` (ล้ม 22 บรรทัดก่อนแก้) · `e2e/design-system.spec.ts` "พื้นทึบ ไม่มีกระจกฝ้า" ทั้ง 7 หน้า — ไม่มีอะไรมี `backdrop-filter` นอกจากฉากหลังเต็มจอ (ล้มครบ 7 ก่อนแก้) · jest 402/402 · design-system + mobile-layout 42/42

## ✅ Session 12 ธ.ค. 2569 (รอบหก) — ฟอนต์เดียว + สีหลัก indigo (branch `ui/in-app-confirm`)

- **เดิม:** โหลด 4 ฟอนต์ — Inter + Noto Sans Thai ผ่าน next/font, Outfit + IBM Plex Sans Thai ผ่าน `@import` จาก Google ใน `globals.css` · `<body>` ใช้ `inter.className` ซึ่ง**ไม่มีตัวไทย** ข้อความไทยนอก `.thai-text` จึงตกไปใช้ฟอนต์ของเครื่อง (ต่างกันทุกเครื่อง) · `primary` ใน tailwind.config เป็นฟ้า sky แต่ปุ่ม/ไฮไลต์ทั้งแอปเป็น indigo ~330 จุด · ไล่สี indigo→purple/pink และหน้าวิซาร์ดนำเข้าเป็นม่วง
- **มติเจ้าของ:** IBM Plex Sans Thai ทั้งแอป · สีหลัก indigo · สีที่สื่อความหมาย (emerald/rose/amber, blue "กำลังทำ"/"ของใหม่", ช่องตัวเลขแยกสีใน AI Brain และแดชบอร์ด) คงไว้
- **แก้:** `IBM_Plex_Sans_Thai` ผ่าน next/font (300–700, thai+latin → `--font-plex-thai`) ตัวเดียว · ลบ `@import` Google และ `font-family` ที่ทับกันใน `globals.css` · `font-sans`/`font-thai` = ตัวแปรนี้ · ลบคลาส `font-noto-sans-thai` (ไม่ใช่คลาสจริง) · `primary` = indigo, `theme-color` = indigo-600 · ไล่สีแบรนด์ → indigo ทึบ, วิซาร์ดนำเข้า purple → indigo, หน้า error นำเข้า sky → indigo
- **ฟอนต์กว้างขึ้นทำให้ตัวเลขล้นบนจอคอม (เจอด้วยเทสต์ใหม่):** แดชบอร์ด "3,058"/"2,089" ถูกตัดเป็น "3..." (6 ช่องที่ 1280px) → 6 ช่องตั้งแต่ 2xl, 3 ช่องต่ำกว่านั้น · AI Brain "94.03%" และ "ประสบการณ์คู่" ล้นช่องครึ่งคอลัมน์ขวา → เรียงลงที่ xl · ตารางคำพ้องต้องเลื่อนแนวนอน ("Management" โดนตัด) → ลด padding · ปุ่มผู้ให้บริการ AI "HUGGINGFACE" ล้น → ชื่อจริง OpenAI / Hugging Face / ในเครื่อง
- **หมายเหตุ:** IBM Plex Sans Thai หนาสุด 700 — `font-black`/`font-extrabold` (~200 จุด) ออกมาหนาเท่า `font-bold` (ข้อความไทยใน `.thai-text` เป็นแบบนี้อยู่แล้ว)
- **เทสต์:** `e2e/design-system.spec.ts` — body/h1/.thai-text/ปุ่มใช้ IBM Plex และไม่มีคำขอไป fonts.googleapis/gstatic (ล้มบนของเดิม: body เป็น `__Inter_...`) + ข้อความ/ตัวเลขไม่ล้นที่ 1280px ทั้ง 7 หน้าทุกแท็บ (ล้ม 4 หน้า) · `touch-audit.ts` เพิ่ม "ตัวเลขถูกตัด" (ตัวเลขที่ truncate เป็น "...") · `__tests__/design/brand-color.test.ts` primary = indigo, theme-color, ไม่มี `from-/via-/to-` purple/blue/pink/sky/violet (ล้ม 3 ก่อนแก้) · jest 401/401 · mobile-layout + accessibility 55/55

## ✅ Session 12 ธ.ค. 2569 (รอบห้า) — กล่องยืนยันในแอปแทน `confirm()`/`alert()` (branch `ui/in-app-confirm` ต่อจาก `fix/settings-dead-buttons`)

- **เดิม:** ลบกฎ Keyword (`/settings` + แท็บเรียนรู้ของ AI), ลบหมวดหมู่, ลบคำพ้อง ใช้ `window.confirm()` · ดาวน์โหลดไฟล์ในประวัติการนำเข้าใช้ `alert()` — หน้าตาต่างกันทุกเครื่อง ปุ่มเป็นภาษาของเครื่อง หยุดทั้งหน้า และ Playwright ต้องดักเหตุการณ์ `dialog` เอง
- **แก้:** `components/ui/ConfirmDialog.tsx` — `const { ask, dialog } = useConfirm()` แล้ว `await ask({ title, message, confirmLabel })` (ตั้งชื่อ `ask` ไม่ใช่ `confirm` ให้เทสต์กันกลับไปใช้ของเบราว์เซอร์แยกออก) · ใช้ `Modal` เดิม ปุ่มยืนยันสีแดง โฟกัสเริ่มที่ "ยกเลิก" (กด Enter พลาดไม่ลบ) Escape/คลิกพื้นหลัง = ยกเลิก ปุ่ม 44px เรียงลงบนจอแคบ · `alert()` → `toast.error` · `Modal` ขึ้นเป็น `z-[60]` — เดิม `z-50` เท่าปุ่ม ☰ ของ Sidebar ที่มาทีหลังใน DOM เลยลอยทับพื้นหลังมืดของหน้าต่างทุกอันบนจอแคบ
- **ข้อความลบหมวดหมู่เขียนตาม FK จริง:** `taxonomy_nodes.parent_id` และ `keyword_rules.category_id` เป็น `ON DELETE CASCADE` (หมวดย่อยทั้งหมดกับกฎคำสำคัญหายตาม) · `products.category_id` เป็น `NO ACTION` (มีสินค้าอยู่ = ลบไม่ได้) · `synonym_lemmas` set null
- **เทสต์:** `__tests__/components/ui/confirm-dialog.test.tsx` 5 ข้อของกล่อง + ข้อกัน `confirm(`/`alert(`/`prompt(` ใน `app/` และ `components/` (ล้มเจอ 6 จุดก่อนแก้) · เทสต์เดิมที่ stub `window.confirm` เปลี่ยนเป็นกดปุ่มในกล่อง + ข้อใหม่ลบคำพ้อง (ล้ม 7 ก่อนแก้) · e2e `synonym-management`, `taxonomy-tree`, `settings-rules` กด `confirm-dialog-accept` แทน `page.once('dialog')` · กล่องที่ 375px ผ่าน touch audit โฟกัสอยู่ที่ "ยกเลิก" · jest 398/398 · tsc ผ่าน · Playwright ทั้งชุด 76/77 — `import-review-feedback.spec.ts` ล้ม 1 ครั้ง (รอ "ตัดสินว่าของใหม่ 1" ไม่เจอหลังกด "คนละตัว" — ไม่มีกล่องยืนยันในเส้นทางนั้น) รันเดี่ยวซ้ำ 3 รอบผ่านครบ
- **ยังไม่แก้ (เจอระหว่างทาง):** ลบหมวดที่ยังมีสินค้า → FK ล้ม → `withErrorHandling` ตอบ 500 ข้อความกลาง ๆ แทนที่จะเป็น 409 บอกว่ามีสินค้าอยู่กี่ตัว

## ✅ Session 12 ธ.ค. 2569 (รอบสี่) — ปุ่มหลอกใน `/settings` (branch `fix/settings-dead-buttons`)

- **ที่เจอ:** ปุ่มแก้ไข/ลบกฎ Keyword ทุกอัน, แก้ไข/ลบกฎ Regex, "Add Identifier"/"Add Keywords" ไม่มี onClick (ปุ่มแก้ไข Regex เปิด state ของหน้าต่างที่ไม่เคยมีใครเขียน) · "JSON Setup" และ "Upload Rule Archive" เปลี่ยนแค่ state บนจอแล้วขึ้น toast ว่าสำเร็จ — รีเฟรชแล้วกลับเป็นของเดิม (คำเตือน "ข้อมูลปัจจุบันจะถูกเขียนทับทันที" ไม่จริง)
- **ตารางเช็ก:** `regex_rules` (10 กฎ) ไม่มีโค้ดใน `src/`, `scripts/` หรือ Edge Function อ่านเลย — มีแค่หน้า `/settings` · `keyword_rules` 145 กฎ ตัวจัดหมวดใช้จริง (`mined_legacy` 94, `contains` 39, `auto_learned` 12)
- **มติเจ้าของ:** กฎ Keyword ลบได้จริง ตัดแก้ไข/เพิ่ม · กฎ Regex ดูอย่างเดียว + ป้ายว่ายังไม่ได้ใช้ตอนจัดหมวด · ตัด JSON Setup และนำเข้า เก็บส่งออก
- **แก้:** ปุ่มลบกฎ Keyword เรียก `DELETE /api/keyword-rules/[id]` (route เดิมของแท็บเรียนรู้ของ AI — service role, 404 เมื่อไม่เจอแถว, สั่ง FastAPI รีโหลดกฎ) ถาม `confirm()` ก่อน การ์ดหายเฉพาะเมื่อ route ตอบสำเร็จ · แท็บ "Import/Export" → "Export" · ตัดหน้าต่าง JSON editor, state ของ rule editor และ icon ที่ไม่มีใครใช้
- **เทสต์:** jest 6 ข้อใหม่ใน `settings-and-synonyms.test.tsx` (ลบสำเร็จ/ล้ม/ยกเลิก, ไม่มีปุ่มหลอก, ป้าย Regex, แท็บส่งออก) ล้ม 5 ก่อนแก้ · `e2e/settings-rules.spec.ts` สร้างกฎทดสอบปิดใช้งานแล้วกดลบผ่านจอ เช็กว่าแถวหายจาก DB จริง — ล้มทั้ง 2 ข้อบนหน้าเดิม ไม่มีแถว `E2E_TMP%` ค้าง · jest 391/391 · tsc ผ่าน · Playwright ทั้งชุด 77/77

## ✅ Session 12 ธ.ค. 2569 (รอบสาม) — หน้าอื่นนอกศูนย์ตรวจข้อมูลใช้ด้วยนิ้วได้ที่ 375px (branch `ui/mobile-other-pages`)

- **วัดก่อนแก้** (ตัววัด `touch-audit.ts` ทุกแท็บ ที่ 375px): `/settings` กฎ Keyword 1,188 ปัญหา — ปุ่มแก้ไข/ลบหลุดจอ**ทุกแถว** (144 กฎ) + ป้ายคำไทย 12px · กฎ Regex 50 · `/taxonomy` แท็บคำพ้อง 448 (ตาราง 5 คอลัมน์โดนตัด, ปุ่มกรองเล็ก, แถวเลื่อนเข้าทีละแถวทำให้ปุ่มโปร่งใสตอนวัด) · `/products` 412 (ตารางโดนตัด, ปุ่ม "ดูรายละเอียด" 40px) · `/` 13, `/ai-brain` 6, `/import` 11 (ไทย 12px, "94.03%" ล้นช่อง)
- **แก้:** `/settings` การ์ดกฎ `p-4` ชื่อ/คำอธิบายตัดบรรทัด ปุ่ม 44px `shrink-0` ป้ายคำ/regex 14px กรอบแท็บ `p-4` ผู้ให้บริการ AI เรียงลงบนจอแคบ · `SynonymsPanel` และ `/products` จอ < 768px เป็นการ์ดแทนตาราง (ตารางเหมือนเดิมบนจอใหญ่ การ์ดไม่มีแอนิเมชันเข้าทีละแถว testid การ์ดไม่ใช้ prefix ที่เทสต์ตารางใช้) · ที่เหลือ ไทย 12px → 14px · "(Operational Portal)" ซ่อนบนจอแคบ (เคยโดน truncate)
- **ตัววัด:** ปุ่มเล็กยอมเศษพิกเซล (< 43.5px — ปุ่ม `h-11` วัดได้ 43.99 ระหว่างแอนิเมชัน) · ช่อง `sr-only` วัดที่ `<label for>` ที่แต่งเป็นปุ่ม (ปุ่มเลือกไฟล์ JSON)
- **เทสต์:** `mobile-layout.spec.ts` ข้อใหม่ "ทุกหน้าใช้ด้วยนิ้วได้ที่ 375px" ไล่ 6 หน้าทุกแท็บ — ล้มครบ 6 ก่อนแก้ · `__tests__/app/products/page.test.tsx` หาในตาราง (jsdom ไม่อ่าน CSS ตาราง+การ์ดอยู่ใน DOM ทั้งคู่) + ข้อใหม่กดการ์ดแล้วเปิดรายละเอียด · jest 385/385 (รอบแรก `CategorizationStep` ล้ม 1 ข้อ รันเดี่ยวผ่าน 4/4 รันทั้งชุดซ้ำผ่าน — ไม่ได้แตะไฟล์นั้น) · tsc ผ่าน · Playwright ทั้งชุด 75/75 · log "Failed to fetch" ใน `synonym-management.spec.ts` มีอยู่แล้วบน main (ถอด SynonymsPanel กลับเป็นของเดิมก็ยังขึ้น) ไม่ได้มาจากงานนี้
- **เจอระหว่างทาง (แก้ในรอบสี่):** ใน `/settings` ปุ่มแก้ไข/ลบของกฎ Keyword ทุกอัน ปุ่มลบกฎ Regex และปุ่ม "Add Identifier"/"Add Keywords" **ไม่มี onClick** กดแล้วไม่เกิดอะไร — UI ปลอมแบบเดียวกับที่ลบไปในรอบสอง 11 ธ.ค.

## ✅ Session 12 ธ.ค. 2569 (รอบสอง) — ต้นไม้หมวดหมู่ใช้ด้วยนิ้วได้ที่ 375px (branch `ui/taxonomy-tree-mobile`)

- **วัดก่อนแก้ที่ 375×812** (`/taxonomy`, ต้นไม้จริง 16 หมวดหลัก + 118 หมวดย่อย ลึก 2 ชั้น): ปุ่มแก้ไข/ลบ**ทุกอัน**หลุดขอบขวาไปอยู่ที่ x=355–503 กดไม่ได้เลยบนมือถือ · ชื่อหมวดถูกบีบเหลือ 72–88px แล้วการ์ด (`overflow-hidden`) ตัดทิ้ง · ตัววัดเจอ 524 ปัญหา · ต้นเหตุ: กรอบรอบต้นไม้ `p-12` + เยื้องชั้นย่อย 88px + การ์ดแถวเดียวไม่ยอมหด + ไอคอนตกแต่ง 56px
- **แก้ (`app/taxonomy/page.tsx`):** จอ < 640px กรอบ 16px · เยื้องชั้นละ 28px (เดิม 88px) · การ์ด `p-4` · ชื่อหมวด `text-base` + `break-words` + `min-w-0` ให้ยืดหดได้ · ป้าย Level ขึ้นบรรทัดใหม่ได้ · ปุ่มแก้ไข/ลบ `shrink-0` 44px · ซ่อนไอคอนโฟลเดอร์บนจอแคบ · จอ ≥640px หน้าตาเหมือนเดิม
- **หลังแก้:** ปุ่มทุกอันอยู่ที่ขอบขวา x=273 · ตัววัดเจอ 0 ปัญหา · ชั้นที่ 3–4 (ยังไม่มีในข้อมูลจริง) จะเหลือที่ให้ชื่อราว 80–110px แต่ตัดบรรทัดได้ ไม่หลุดจอ
- **ตัววัด `e2e/support/touch-audit.ts`:** เพิ่มข้อ "ปุ่มหลุดจอ" (ยกเว้นกล่องที่ปัดแนวนอนได้จริง — ดู `scrollWidth` ด้วย เพราะ `overflow-y-auto` ทำให้ `overflowX` คำนวณเป็น auto) และรับ `root` เพื่อวัดเฉพาะส่วน · `mobile-layout.spec.ts` ข้อใหม่ "ต้นไม้หมวดหมู่ใช้ด้วยนิ้วได้ที่ 375px" วัดเฉพาะ `data-testid="taxonomy-tree"` — ล้มก่อนแก้ (524) · ส่วนอื่นของหน้า `/taxonomy` (ปุ่ม CREATE NODE, ตัวอักษรอังกฤษตัวใหญ่) อยู่ในงานข้อ 3
- **ต้นเหตุ `taxonomy-tree.spec.ts` ล้มเป็นพักๆ (ล้มรอบขั้น C, รอบ PR #33 และรอบแรกของงานนี้):** `loadCategories()` ตั้ง `isLoading=true` ทุกครั้ง หลังบันทึก/ลบ ทั้งหน้าจึงกลายเป็นตัวโหลดเต็มจอ ต้นไม้ถูกถอดแล้วสร้างใหม่ — ภาพตอนล้มเป็นหน้า "Scanning Taxonomy Tree..." ปุ่มลบที่เทสต์ถืออยู่หลุดจาก DOM · ผลกับคนใช้: แก้ไขหมวดหนึ่งครั้ง หน้าเด้งกลับบนสุดของต้นไม้ 134 การ์ด · แก้: ตัวโหลดเต็มจอเฉพาะตอนเปิดหน้าครั้งแรก · เทสต์เก็บ element ต้นไม้ไว้ก่อนบันทึกแล้วตรวจ `isConnected` หลังบันทึก — ล้มก่อนแก้ทุกครั้ง ผ่าน 4/4 หลังแก้ · ไม่มีแถว `E2E_TMP%` ค้าง
- **เทสต์:** jest 384/384 · tsc ผ่าน · Playwright ทั้งชุด 69/69

## ✅ Session 12 ธ.ค. 2569 — ปิดบอทรีวิว Gemini ที่แดงทุก PR (branch `ci/gemini-bot-off`)

- **CI `python` บน main เขียวแล้ว** ตั้งแต่ merge PR #32 (11 ธ.ค.) · 348 ผ่าน 2 ข้าม เท่ากับจำนวนข้ามก่อนหน้า PR #33 ก็ผ่าน
- **ต้นเหตุ check `review / review` แดง (ที่บันทึกรอบสี่เดาว่าเป็นคีย์/โควตา):** ใน log ของรัน PR #33 ค่า `GEMINI_API_KEY` และ `GOOGLE_API_KEY` ว่าง Gemini CLI หยุดด้วย error code 41 "Please set an Auth method" ก่อนเรียก API · ในประวัติรันของ Gemini Dispatch ไม่มีรอบที่สำเร็จเลย · อีเมล Google AI Studio 8 ธ.ค. แจ้งว่า Gemini API ถูกหยุดเพราะชนเพดานค่าใช้จ่าย จึงจะติดต่อแม้ใส่คีย์แล้ว
- **แก้:** job `dispatch` ใน `gemini-dispatch.yml` และ job `triage` ใน `gemini-scheduled-triage.yml` รันเฉพาะเมื่อ repo variable `GEMINI_ENABLED` เป็น `'true'` · ไม่ได้ตั้งไว้ จึงข้ามทั้งชุดและไม่ขึ้นแดง · Codex ยังรีวิวทุก PR ตามเดิม · จะเปิดกลับ: ใส่ secret `GEMINI_API_KEY` ปลดเพดานใน AI Studio แล้วตั้ง `GEMINI_ENABLED=true`

## ✅ Session 11 ธ.ค. 2569 (รอบห้า) — ศูนย์ตรวจข้อมูลคืนจอให้เนื้อหาบนมือถือ (branch `ui/data-quality-header-scroll`)

- **วัดก่อนแก้ที่ 375×812:** แถบหัว 89px + แท็บ 5 อันขึ้น 3 แถว เนื้อหาเริ่มที่ y=271 เหลือที่ทำงาน 541px (ส่วนหัวกิน 33% ของจอ) ทุกแท็บเหมือนกัน
- **มติเจ้าของ:** จอ < 640px ใช้ช่องเลือก (`<select>`) แถวเดียวแทนแถวแท็บ (เลือกแทนแท็บปัดซ้ายขวา และแทนให้หัวเลื่อนหายไปกับเนื้อหา) · จอ ≥640px เป็นแท็บเหมือนเดิม
- **แก้:** `app/data-quality/page.tsx` เพิ่ม `<select data-tab-select>` (`sm:hidden`, label "เลือกส่วนงาน", `text-base` กัน iOS ซูม) แถวแท็บเป็น `hidden sm:flex` · แท็บตรวจของเก่า/ส่งออก POS ขอบ 16px บนมือถือ (เดิม 32px) · `Header.tsx` บนจอ < 640px `py-2` + ชื่อหน้า `text-xl` (ทุกหน้า) · ปุ่ม ☰ ใน `Sidebar.tsx` ขยับเป็น `top-2.5` ให้ตรงกลางหัวที่เตี้ยลง
- **หลังแก้:** หัว 65px เนื้อหาเริ่มที่ y=134 เหลือที่ทำงาน 678px (84% ของจอ)
- **เทสต์:** `mobile-layout.spec.ts` ข้อใหม่ "ศูนย์ตรวจสอบข้อมูลเหลือที่ให้ทำงานบนมือถือ" (เนื้อหาเริ่ม ≤140px, ช่องเลือกเปิดส่วนงานได้, ≥640px ยังเป็นแท็บ) — ล้มก่อนแก้ · `e2e/support/tabs.ts` (`viewOpeners`, `openDataQualityTab`) ให้เทสต์เปิดมุมมองผ่านตัวที่มองเห็นจริง ใช้ใน mobile-layout, accessibility, verify-touch · jest 384/384 · tsc ผ่าน

## ✅ Session 11 ธ.ค. 2569 (รอบสี่) — CI python กลับมาเขียว + ด่านตรวจใช้ด้วยนิ้วได้ (หลัง PR #31)

- **CI `python` แดงตั้งแต่ merge PR #30:** `tests/utils/api_helpers.py` import `requests` แต่ไม่มีใน `requirements.txt` — เคยติดมากับ `huggingface_hub` ซึ่งรุ่น 2.x ย้ายไปใช้ `httpx` pytest จึงพังตอนโหลด `tests.fixtures` ก่อนรันข้อแรก (ในเครื่องยังมีเพราะ `pyiceberg` ดึงมา) · เพิ่ม `requests>=2.28.0` · ไล่ import ของ third-party ทุกตัวที่ CI โหลดแล้ว ไม่ขาดตัวอื่น (`psutil` ห่อ try/except อยู่แล้ว)
- **รีวิว Codex ใน PR #31 (ถูกต้อง):** ด่าน 2 ช่องกรอกราคา/หน่วย/บาร์โค้ดสูง 38px, checkbox 16px — เทสต์เดิมไม่เห็นเพราะคิวว่าง · แก้เป็น 44px, checkbox 20px ในพื้นที่แตะ 44px ผ่าน `<label>` · `e2e/verify-touch.spec.ts` ใหม่ สร้างสินค้าทดสอบเข้าคิวด่าน 1 และด่าน 2 วัดที่ 375px โดยไม่กดตัดสิน แล้วลบทิ้ง (ยืนยันเหลือ 0 แถว)
- **เจอเพิ่มจากภาพจริง:** ชื่อสินค้าที่ไม่มีช่องว่าง (รหัสรุ่น/SKU) ล้นขอบการ์ดในทั้งสองด่าน ตัววัดเดิมจับไม่ได้เพราะกรอบอยู่ในจอแต่ข้อความล้นกรอบ · `touch-audit.ts` เพิ่มการตรวจ scrollWidth > clientWidth · ใส่ `break-words` ให้ชื่อ/Cleaned/ชื่อของเดิม
- **CI รอบแรกของ PR #32 เผยอีก 2 ต้นเหตุที่ `requests` บังไว้** (pytest รันได้แล้ว 345 ผ่าน 3 ล้ม): `scripts/apply_agent_dedup_judgments.py` import `psycopg2` ที่หัวไฟล์ แต่ไม่มีใน requirements → เพิ่ม `psycopg2-binary>=2.9.0` (ตัวเดียวกับใน `.venv`) · `test_security.py::test_upload_filename_sanitization` ใช้ `os.path.basename` ซึ่งบน Linux ไม่ตัด `\` ชื่อไฟล์แบบ Windows จึงหลุด path มา (ในเครื่องผ่านเพราะเป็น Windows) → ใช้ `ntpath.basename` ที่ตัดทั้งสองแบบบนทุก OS · หมายเหตุ: เทสต์นี้ทดสอบฟังก์ชันที่นิยามในตัวเทสต์เอง แอปไม่มีตัว sanitize ชื่อไฟล์จริง · `pytest tests/unit` ในเครื่อง 350/350
- **check `review / review` (Gemini CLI) แดง:** หยุดใน 20 วินาที ไม่มีข้อความ error ใน log น่าจะเป็น API key/โควตาใน secrets ของ repo — ไม่ใช่โค้ด ต้องให้เจ้าของ repo ดู
- **เทสต์:** jest 384/384 · tsc ผ่าน · Playwright ทั้งชุด 66/66

## ✅ Session 11 ธ.ค. 2569 (รอบสาม) — รองรับมือถือ ขั้น A–B (branch `ui/remove-fake-status`)

- **ตรวจจริงที่ 375px ก่อนแก้** (7 หน้า 15 มุมมอง): ปุ่ม ☰ ทับชื่อหน้าทุกหน้า · 6/7 หน้าขึ้นชื่อ "แดชบอร์ด" · ขอบ main 40px/ข้าง · จอแรกเป็นหัวข้อโฆษณาทั้งจอ · แท็บล้นจอ · ปุ่มแก้ไข/ลบซ่อนจนกว่าจะ hover (taxonomy 268, settings 286, คำพ้อง 96, Recheck 10) · ตัวอักษรไทย <14px เป็นส่วนใหญ่ของบางหน้า
- **มติเจ้าของ:** เน้นศูนย์ตรวจข้อมูลให้ใช้บนมือถือได้จริง · ตัดหัวข้อโฆษณาออกทุกจอ · ทำต่อบน branch เดียวกัน
- **ขั้น A:** Header เว้นที่ให้ปุ่ม ☰ (ปุ่ม 44px) · ทุกหน้าส่งชื่อหน้าเอง · ขอบ main 16px บนมือถือ
- **ขั้น B:** ตัด `<h1>` หัวข้อโฆษณาทุกหน้าและทุกแท็บของศูนย์ตรวจข้อมูล (เหลือ h1 เดียวในแถบหัว) · ย้ายตัวเลขจริงที่เคยซ่อนบนจอเล็กขึ้นมาเป็นแถบสั้น (แดชบอร์ด, สมองกล AI) · ลบป้าย "v2.4.0 Engine" และ "3,103 approved" ที่เขียนตาย (ของจริงตอนนี้ 3,058) · แท็บใช้ชื่อไทยสั้นและขึ้นบรรทัดใหม่แทนการปัด · `<main>` ซ้อนใน VerifyTab/AutoLearnTab เปลี่ยนเป็น div
- **เทสต์:** `e2e/mobile-layout.spec.ts` (17 ข้อ: ชื่อหน้า, ปุ่มเมนูไม่ทับ, ขอบ, h1 เดียวต่อมุมมอง, แท็บเห็นครบ) · เทสต์ 4 จุดที่ใช้ข้อความหัวข้อเป็นสัญญาณโหลดเสร็จเปลี่ยนไปรอปุ่ม/แท็บจริง · jest 382/382 · tsc ผ่าน · Playwright ทั้งชุด 63/63
- **ขั้น C (ศูนย์ตรวจข้อมูล):** ตัวอักษรไทยในทั้ง 5 แท็บขึ้นเป็น 14px (`text-xs` → `text-sm`) · ปุ่ม/ช่องเลือกสูงอย่างน้อย 44px · slider สูง 44px · แถบขั้นตอน 1–5 บนจอแคบเหลือแค่ตัวเลข + "ขั้นที่ n/5 · ชื่อ" บรรทัดเดียว · คลาสใหม่ `reveal-on-hover` ใน `globals.css` ซ่อนปุ่มเฉพาะอุปกรณ์ที่มีเมาส์ ใช้แทน `opacity-0 group-hover:opacity-100` ทั้ง 5 จุด (เรียนรู้ AI, settings ×2, taxonomy, คำพ้อง) และ `__tests__/accessibility/conventions.test.ts` ห้ามแบบเดิมทั้งรีโป
- **เทสต์ขั้น C:** `mobile-layout.spec.ts` เพิ่มข้อ "ศูนย์ตรวจสอบข้อมูลใช้ด้วยนิ้วได้" ไล่ทุกแท็บและทุกด่านย่อย (ปุ่ม ≥44px, ไม่มีปุ่มโปร่งใส, ไทย ≥14px, ข้อความไม่โดนตัด) · jest 383/383 · tsc ผ่าน · Playwright ทั้งชุดรอบแรก 63/64 (`taxonomy-tree.spec.ts` ล้มครั้งเดียว ไม่ได้เก็บสาเหตุ) รันซ้ำ 4/4 และทั้งชุดรอบสอง 64/64
- **ข้อจำกัด:** ตอนวัดคิวด่าน 1/2 และคู่ซ้ำว่าง (0 รายการ) หน้าการ์ดตัดสินคู่ซ้ำจึงไม่ได้ถูกวัดกับข้อมูลจริง — แก้ด้วยการเปลี่ยนคลาสในโค้ดชุดเดียวกัน แต่ยังไม่เห็นบนจอ
- **ขั้น D:** ตารางคู่ซ้ำ 5 คอลัมน์ (แท็บของซ้ำ ขั้น 3) แสดงเฉพาะจอ ≥768px จอแคบเป็นการ์ดต่อคู่ (`dedup-pair-card-*`, ข้อมูลเดียวกัน ป้าย ML/Agent มาจากฟังก์ชัน `mlLabelOf`/`agentLabelOf` ที่ใช้ร่วมกัน) · ตาราง POS export มีการ์ดจอแคบอยู่ก่อนแล้ว · ตัววัดใช้ด้วยนิ้วย้ายไป `e2e/support/touch-audit.ts` · `dedup-scan.spec.ts` เพิ่มข้อสแกนจริงที่ 375px แล้ววัดทั้งหน้าสรุปและหน้าตัดสินรายคู่ (ขั้น 4, ไม่กดตัดสิน) — ปิดข้อจำกัดของขั้น C ที่ยังไม่เคยวัดหน้านี้กับข้อมูลจริง
- **บั๊กที่ขั้น C ก่อไว้เองและแก้แล้ว:** regex ที่เติม `min-h-[44px]` ไปจับ `py-1` กลาง `py-1.5` ได้คลาส `min-h-[44px].5` ที่ Tailwind ไม่สร้าง (5 ปุ่ม: ปุ่มกรองผล Agent, ปุ่มยืนยันใน dedup ×2, ดาวน์โหลด POS, VerifyTab) — `conventions.test.ts` เพิ่มข้อห้ามคลาส arbitrary-value ที่มี `.ตัวเลข` ต่อท้าย
- **เทสต์ขั้น D:** jest 384/384 · tsc ผ่าน · Playwright ทั้งชุด 65/65
- **ยังเหลือ:** แถบหัว + แท็บของศูนย์ตรวจข้อมูลไม่เลื่อนตามเนื้อหา กินจอ ~270px จาก 812px บนมือถือ (แท็บอยู่นอกกล่องเลื่อนของแต่ละแท็บ ต้องปรับโครงหน้า) · นอกศูนย์ตรวจข้อมูล: ต้นไม้หมวดหมู่ชั้นลึกถูกตัดขอบขวา, ตัวอักษรไทย <14px และปุ่ม <44px ในหน้าอื่น

## ✅ Session 11 ธ.ค. 2569 (รอบสอง) — ลบ UI ปลอมบนหัวเว็บและเมนูข้าง (ข้อ 1 จากรีวิว UI/UX)

- **ที่มา:** รีวิว UI ทั้งแอปด้วยสกิล `ui-ux-pro-max` (ติดตั้งแบบ global ที่ `~/.claude/skills/`) เจอของที่ไม่ได้มาจากระบบจริงแสดงอยู่ทุกหน้า
- **ลบจาก `Header.tsx`:** กระดิ่งแจ้งเตือน 3 รายการที่เขียนตาย (ขึ้นเลข 3 ตลอด) · ช่อง "ค้นหาข้อมูล..." ที่ไม่มี handler · อีเมล `admin@company.com` · ปุ่ม "ตั้งค่าบัญชี" ที่ไม่มี onClick — เมนูผู้ใช้เหลือแค่ "ออกจากระบบ" ที่ทำงานจริง
- **ลบจาก `Sidebar.tsx`:** การ์ด "Service Status · All Systems Green" ที่เขียวตลอดแม้ FastAPI ล่ม และ "Build Signature phayak-nexus-v1.2" ที่ไม่ใช่เวอร์ชันจริง
- **เทสต์:** `__tests__/components/Layout/no-fake-ui.test.tsx` (5 ข้อ, fail ก่อนแก้ 4 ข้อ) · jest 382/382 ผ่าน (3 suites ใน `__tests__/integration/` ล้มเพราะไม่มี `.env.local` ตามเดิม) · tsc ผ่าน · Playwright `accessibility.spec.ts` + `taxonomy-tree.spec.ts` 29/29 ผ่าน (รวม axe และ 375px)
- **ข้อที่เหลือจากรีวิว (ยังไม่ทำ):** 2) ฟอนต์ 3 ชุด ใช้จริงแค่ IBM Plex Sans Thai/Outfit ที่ดึงจาก Google ทุกครั้ง · 3) `primary` ใน tailwind เป็น sky แต่โค้ดใช้ indigo ~290 ที่ · 4) ปุ่มแก้ไข/ลบโผล่เฉพาะตอน hover (taxonomy, synonyms, settings, auto-learn) · 5) `confirm()`/`alert()` 5 จุด · 6) ศัพท์อังกฤษตกแต่ง · 7) glassmorphism/blur ไม่เข้ากับงานตารางข้อมูล · 8) `text-xs` 314 ที่ · 9) อีโมจิในตัวเลือกสถานะ `/products`

## ✅ Session 11 ธ.ค. 2569 — CI บน GitHub (branch `ci-green`)

- **ก่อนแก้:** CI ล้มทุก run บน `main` อย่างน้อยตั้งแต่ 8 พ.ย. ที่ขั้น `black --check .` (repo ไม่เคยจัดรูปแบบ + `test_ml.py` ที่ root อ่านไม่ออก) จึงไม่เคยถึงขั้นรันเทสต์ · แอปรายงาน "ไม่มี check" บน PR #28 ทั้งที่ล้ม · `package-lock.json` ไม่ตรง `package.json` (ขาด `openapi-typescript`) `npm ci` จึงล้มด้วย
- **CI ใหม่ (`.github/workflows/ci.yml`):** Python 3.12 + torch CPU → `compileall` + `pytest tests/unit` · Node 24 → `npm ci` + `tsc --noEmit` + `jest --ci` (`CI=true` ข้าม `__tests__/integration/`) · ตัดขั้นจัดรูปแบบออก · ไม่รัน integration/Playwright เพราะไม่มี Supabase/FastAPI/`model_cache/`
- **แก้ประกอบ:** ลบ `test_ml.py` · เทสต์แปลง path โมเดลใช้ `tests/fixtures` แทน `model_cache/` และข้ามเทสต์โหลดโมเดล fine-tune เมื่อไม่มีไฟล์ · `jest.config.js` ไม่นับ `__tests__/setup/` เป็นเทสต์ · ซิงก์ lock · เพิ่ม `scipy` ใน `requirements.txt` (ใช้ตรงใน `src/utils/error_bound.py`)
- **จำลองบนสำเนาสะอาด (git worktree ไม่มี `.env.local`/`model_cache/`):** pytest unit 349 ผ่าน 1 ข้าม · `npm ci` ผ่าน · jest 377/377 (44 suites) · tsc ผ่าน — ยังไม่ได้รันบน GitHub จริง (Python 3.12 บน Linux ยังไม่ได้ยืนยัน)

## ✅ Session 10 ธ.ค. 2569 (รอบแปด) — วงเรียนรู้จัดหมวด: อนุมัติหมวดเองเมื่อพิสูจน์ได้ + เทรนใหม่จากคน (branch `category-learning-loop` ต่อจาก `ml-dedup-loop-phase1`)

- **มติเจ้าของ:** อนุมัติหมวดเองที่ความมั่นใจ ≥ 0.7 · เทรนใหม่อัตโนมัติทุก 50 ตัวที่คนยืนยันหมวด
- **ก่อนแก้:** สินค้านำเข้าที่คนยืนยันหมวดมี 0 ตัว · LogReg ไม่เคยเรียนจากคน (`/api/classify/retrain` ไม่มีผู้เรียก, เขียนทับไม่มีด่าน, `include_approved_db` ดึงสำเนาข้อมูลเก่า 3,058 แถวที่อาจรั่ว test split) · ขั้นจัดหมวดใน wizard สุ่มหมวดและความมั่นใจปลอม 50–100% (`Math.random`) เมื่อ backend ล่ม
- **วัดบน test split 595 (ก่อนเขียนโค้ด):** มั่นใจ ≥ 0.7 → 489 รายการ (82%) ผิด 9 (1.8%) ขอบบน 3.2% · ≥ 0.6 ขอบบน 4.7% ชิดเกณฑ์เกินไป
- **โค้ด:** `src/services/category_learning.py` (`AutoApprovePolicy`, `measure_auto_approve`, `human_confirmed_rows`, `CategoryLearningLoop` มีด่าน top-1 + ตัวนับ 50) · `src/utils/error_bound.py` ใช้ร่วมกับฝั่งตรวจซ้ำ · `/api/classify/category` ส่ง `auto_approve` · `/api/classify/retrain` ผ่านด่าน ไม่มี body · รอบอัตโนมัติใน `api_server.py` · wizard อนุมัติไว้ก่อนให้คนกดปฏิเสธได้ · `/api/import/commit` ตั้ง `approved` + `category_decided_by: ml_auto` เฉพาะ `pending_review_category` และนับเฉพาะแถวที่แก้จริง (`.select('id')`) · ลบการสุ่มหมวดปลอม
- **เทรนสดหลังแก้:** ผ่านด่าน 531/595 เท่าเดิม · `auto_approve` 489/9/0.0319 **เปิดแล้ว** · accuracy test 89.2% / 94.5% / 91.9% เท่าเดิม
- เทสต์: pytest 380 ผ่าน · jest 377/377 · `tsc` ผ่าน · Playwright 5/5 รวม `e2e/import-category-auto-approve.spec.ts` (wizard จริง: "ไขควงทดสอบระบบ E2E" อนุมัติเอง, ตัวไม่มั่นใจรอ Verify, ลบแถวทดสอบแล้ว)
- **ยังไม่รู้:** ความแม่นบนสินค้านำเข้าจริง — วัดได้เมื่อมีสินค้าที่คนยืนยันจากไฟล์จริง (ตอนนี้ 0) · สินค้า `ml_auto` ที่คนแก้หมวดทีหลังที่หน้าอื่นยังติดป้าย `ml_auto` จึงไม่ถูกนำไปเทรน

## ✅ Session 10 ธ.ค. 2569 (รอบเจ็ด) — ช่วงที่ 3 ส่วนสอง: ML ตัดสิน "ไม่ซ้ำ → ของใหม่" เองเมื่อพิสูจน์ได้ (branch `ml-dedup-loop-phase1`)

- **กติกา (มติเจ้าของ):** ทิศเดียว — คู่ที่ ML คิดว่าซ้ำไปถึงคนเสมอ · เฉพาะโซนรีวิว 0.80–0.95 ที่กฎตัวเลขตัดสินไม่ได้ · ML มั่นใจว่าไม่ซ้ำ ≥ 0.9 · เปิดเองเมื่อขอบบน 95% (Clopper–Pearson) ของอัตราผิดบนชุดทดสอบตายตัว ≤ 5%
- **วัดเฉพาะโซนรีวิว ไม่ใช่ทั้งชุดทดสอบ:** ข้อเสนอแรกนับ 39 คู่ (ขอบบน 7.4%) แต่รวมคู่คะแนน < 0.80 ที่แยกง่าย · เฉพาะกลุ่มที่เครื่องจะตัดสินจริงมี **9 คู่ ผิด 0 ขอบบน 28.3% → ปิดอยู่** · ต้องมีราว 59 คู่ผิด 0 · เปลี่ยนได้ที่ `REVIEW_BAND` / `AUTO_NEW_MIN_PROBA` ใน `ml_feedback_learning.py`
- **โค้ด:** `AutoNewPolicy` + `measure_auto_new` เก็บในไฟล์โมเดล (ไฟล์ไม่มีค่า = ปิด) วัดใหม่ทุกรอบเทรนรวม `kept_current` · `/import-dedup` ส่ง `mlDifferentProbability`/`mlAutoNew` · `isMlAutoNew` + `classifyDedupBucket` ใน `utils/price.ts` · การ์ด "สร้างเป็นของใหม่" บอกจำนวนที่ ML ตัดสิน · `/api/import/commit` บันทึก `import_ml_new` (`reviewed: false`, `labelled_by: ml_auto`) และ `metadata.dedup_decided_by` · `/learn/status` แสดง `auto_new` · `npm run gen:types` แล้ว
- เทรนสดหลังแก้: ชุดทดสอบ 75 คู่ ถูก 69 ทายซ้ำผิด 4 ทายไม่ซ้ำผิด 2 (เท่าเดิม) · `auto_new` 9/0/0.2831/ปิด
- เทสต์: pytest 366 ผ่าน · jest 370/370 · `tsc` ผ่าน · Playwright wizard/Verify 4/4 · **ยังไม่ได้เห็นการตัดสินเองบนหน้าเว็บจริง** เพราะสิทธิ์ยังปิด — ทดสอบด้วย jest แบบ mock backend

## ✅ Session 10 ธ.ค. 2569 (รอบหก) — ช่วงที่ 3 ส่วนแรก: ML ตรวจซ้ำในหน้านำเข้าได้ชื่อแบบเดียวกับตอนเทรน (branch `ml-dedup-loop-phase1`)

- **ปัญหา:** wizard ส่งชื่อที่ล้างแล้วให้ `/import-dedup` แต่ ML เทรนจากชื่อดิบ · วัดบนชุดทดสอบตายตัว 75 คู่ (`.scratch/ml-phase3/measure_import_shape.py`): ชื่อเป็นตัวทำให้คำทายเปลี่ยน 4 คู่ (คะแนนจากตัวล้างคนละแบบเปลี่ยน 0 คู่) · ยิงจริง 150 ชื่อ (`compare_live_inputs.py`): คำทายเปลี่ยน 20 ชื่อ **ทุกชื่อไปทาง "ไม่ซ้ำ"** ซึ่งเป็นทิศที่ช่วงที่ 3 จะให้เครื่องตัดสินเอง
- **แก้:** `DeduplicationStep` ส่ง `wizardItemOriginalName` (ชื่อตามไฟล์) และผูกผลกลับด้วยฟังก์ชันเดียวกัน · FastAPI ไม่ต้องแก้ เพราะล้างด้วยตัวเดียวกับ `/clean` เองอยู่แล้ว · คู่ในสตอก 150/150 และกฎตัวเลข 150/150 เหมือนเดิม คะแนนต่าง 1 ชื่อ เพราะตัวล้างแบบนำเข้าล้างซ้ำแล้วไม่เท่าเดิมเมื่อมี `""` (เดิมล้าง 2 รอบ ตอนนี้รอบเดียว ตรงกับ `metadata.clean_name`)
- เทสต์: pytest 357 ผ่าน · jest 365/365 · `tsc` ผ่าน · Playwright wizard 3/3

## ✅ Session 10 ธ.ค. 2569 (รอบห้า) — ปิดช่องที่คำตัดสินของคนไม่ถึง ML ตรวจซ้ำ + เทรนใหม่อัตโนมัติ (branch `ml-dedup-loop-phase1`)

- **wizard:** คนกด "ไม่ซ้ำ" ในขั้นรีวิว → บันทึกคู่ลง `similarity_matches` (`is_duplicate: false`, `reviewed: true`, `labelled_by: wizard_review`) · เดิมบันทึกเฉพาะของซ้ำ คำตัดสิน "ไม่ซ้ำ" หายหมด · ของใหม่ที่เครื่องตัดสินเองยังไม่บันทึก (ไม่มีคนยืนยัน)
- **หน้า Verify (ด่านตรวจของซ้ำ):** `keep`/`discard` บันทึกคู่กับ `metadata.matched_product_id` ลง `similarity_matches` แทน `human_feedback` ที่ตัวเทรนไม่เคยอ่าน (ตอนนี้ตารางนั้นไม่มีใครเขียนแล้ว) · `discard` เปลี่ยนเป็นสถานะ `rejected` แทนการลบแถว เพราะ FK `ON DELETE CASCADE` จะลบคู่ทิ้งไปด้วย · ตอบ `feedback_recorded`
- **เทรนอัตโนมัติ:** FastAPI เช็กทุก 10 นาที (`_auto_retrain_loop` ใน `api_server.py`) เทรนเมื่อคู่ที่คนตรวจเพิ่มครบ 20 (`retrain_if_due`) ผ่านด่านเดิมของรอบสี่ ตัวนับอยู่ที่ `model_cache/feedback_model.joblib.state.json` · ไม่ผ่านด่านก็เลื่อนตัวนับ error ไม่เลื่อน · ล็อกกันปุ่มกับรอบอัตโนมัติเทรนพร้อมกัน · วัดกับ DB จริง: คู่ที่คนตรวจแล้ว 529 รอบแรกแค่จดตัวเลข (โมเดลใช้งานได้อยู่)
- `tests/unit/test_reviewed_means_human.py` เพิ่ม `verify/route.ts` เป็นจุดที่คนตัดสินจริง
- เทสต์: pytest 355 ผ่าน 1 ข้าม · jest 364/364 (4 suite integration ล้มตามที่รู้กัน) · `tsc` ผ่าน · insert คู่รูปแบบใหม่กับ DB จริงใน transaction แล้ว rollback ผ่าน
- **ทดสอบผ่านหน้าเว็บจริง (Playwright + DB จริง):** `e2e/verify-dedup-feedback.spec.ts` (กดไม่ซ้ำ/ทิ้งในหน้า Verify) · `e2e/import-review-feedback.spec.ts` (กด "คนละตัว" ในขั้นรีวิวของ wizard ด้วย "กาวตราช้าง สีพิเศษ" คะแนน 0.869) — ตรวจแถวใน `similarity_matches` และสถานะสินค้า แล้วลบข้อมูลทดสอบทิ้ง · ข้อมูลถูกทุกรอบจาก 3 รอบ · ระวัง: ปุ่ม "ดำเนินการต่อ" ส่ง state ที่วาดล่าสุด เทสต์ต้องรอตัวนับ "ตัดสินว่าของใหม่" ก่อนกด · พบ 404 ชั่วคราวจาก `/api/import/history` 1 ครั้งระหว่าง dev server คอมไพล์ ยิงซ้ำ 5 ครั้งได้ 200

## ✅ Session 10 ธ.ค. 2569 (รอบสี่) — ซ่อมโมเดล ML ตรวจซ้ำที่พังเงียบ + ด่านวัดผลก่อนใช้โมเดลใหม่ (branch `ml-dedup-loop-phase1`)

- **ตรวจทั้งเส้นนำเข้า:** สคริปต์ `.scratch/import-pipeline-audit/measure_mismatches.py` วัดจุดที่สองฝั่งไม่ตรงกัน 11 จุด ผลอยู่ใน `results.json` ข้างกัน
- **ต้นเหตุ:** `feedback_model.joblib` (7 ธ.ค.) เก็บ `FeatureExtractor` ทั้งก้อน แต่ `71e997ad` (9 ธ.ค.) เพิ่ม `_word_processor`/`canonicalizer` และเปลี่ยนวิธีคิด word overlap ทำให้ `extract_features` พังด้วย `AttributeError` ทุกครั้ง · `/import-dedup` กลืน error เงียบ (สแกนสตอกขึ้น "ระบบ AI ขัดข้อง")
- **แก้:** ไฟล์โมเดลเก็บ `feature_version` กับ scaler ไม่เก็บ extractor ทั้งก้อน · เลขไม่ตรง = ไม่โหลด แล้วบอกเหตุผลที่ `/learn/status` และ `/health` (`ml_dedup_model`) · `retrain_model` กันคู่ ~1 ใน 5 เป็นชุดทดสอบตายตัว (`is_holdout_pair` กุญแจ = ชื่อที่ล้างแล้ว) แล้วใช้โมเดลใหม่เฉพาะเมื่อทายว่า "ซ้ำ" ผิดไม่มากขึ้นและตอบถูกไม่น้อยลง (`passes_gate`) ไม่ผ่าน = `status: kept_current` · สำรองไฟล์เดิมที่ `.bak` · หน้า Dedup และ AI Brain ไม่ขึ้น "สอนสำเร็จ" เมื่อ `kept_current`
- **มติเจ้าของ:** ทายว่า "ซ้ำ" ผิด (สินค้าใหม่ไม่ได้เข้า POS) แย่กว่าทายว่า "ไม่ซ้ำ" ผิด · เกณฑ์ให้เครื่องตัดสินแทนคน: ผิด ≤ 5% · เทรนใหม่อัตโนมัติ (ยังไม่ได้ทำ — ช่วงที่ 2)
- **วัดหลังเทรนใหม่ (ชุดทดสอบตายตัว 75 คู่ที่กฎตัวเลขตัดสินไม่ได้ คนบอกซ้ำ 12 · ไม่ซ้ำ 63):** ถูก 69 · ทายซ้ำผิด 4 · ทายไม่ซ้ำผิด 2 · ถ้าให้เครื่องตัดสิน "ไม่ซ้ำ" เมื่อ p ≥ 0.6: ตัดสินได้ 55/75 (73%) ผิด 0 (ขอบบนแบบ rule of three ≈ 5.5% ชุดยังเล็กเกินจะยืนยันเกณฑ์ 5%)
- เทสต์: `tests/unit/test_dedup_model_gate.py` 11 ข้อ · pytest 349 ผ่าน 1 ข้าม · jest 361/361 (4 suite integration ล้มตามที่รู้กัน) · `tsc` ผ่าน
- **ค้าง (ช่วงที่ 2):** คำตัดสิน "ไม่ซ้ำ" ใน wizard ไม่ถูกบันทึก (`import/commit/route.ts:235`) · หน้า Verify เขียน `human_feedback` ที่ตัวเทรนไม่อ่าน · เทรนอัตโนมัติ · **(ช่วงที่ 3)** `/import-dedup` ป้อนชื่อล้างแล้วฝั่งเดียว + คะแนนจากตัวล้างคนละแบบกับตอนเทรน (`internal_match.py:797-798`) ต้องแก้ก่อนให้ ML ตัดสินถัง

## ✅ Session 10 ธ.ค. 2569 (รอบสาม) — จัดตัวล้างชื่อเหลือ 3 แบบที่มีชื่อ + ขั้นจัดหมวดส่งชื่อเดิม (branch `feat/import-agreed-cleaner`)

- **ทำไมไม่รวมทุกแบบเป็นตัวเดียวแล้วสร้างใหม่หมด:** ตัวทายหมวด (LogReg, centroid, โมเดล fine-tune ฝั่งจัดหมวด) เทรนจาก**ชื่อดิบ** ไม่ผ่านตัวล้างใดเลย จึงไม่ได้อะไรจากการรวม · ต้องขุด keyword/ตรวจคำพ้อง/เทรน ML ตรวจซ้ำใหม่ (~1-2 ชม.) และกฎอ่านตัวเลข (`_collapse` ใน `product_identity.py`) ห้ามรวมเพราะผล "ทิ้งผิด 0" วัดกับกฎตัวนั้น
- **ขั้นจัดหมวดส่งชื่อเดิมในไฟล์:** `utils/wizard-item-name.ts` (`wizardItemOriginalName`) ใช้ทั้ง `CategorizationStep` (ชื่อที่ส่งไป `/api/classify/category`) และ `WizardTab` (`name_th` + จับคู่ชื่อ → id) · ชื่อที่ล้างแล้วเหลือใช้แค่หาของซ้ำ
- **factory 3 ตัว** ใน `fresh_implementations.py`: `create_standard_name_cleaner` (แบบเดิมค่าตั้งต้น) · `create_import_name_cleaner` · `create_space_insensitive_cleaner` (กันชุดทดสอบหลุด + ข้อมูล fine-tune) — เปลี่ยนทุกจุดที่เคยสร้าง `ThaiTextProcessor(...)` เอง (src 8 จุด, scripts 8 ไฟล์) ผลเหมือนเดิมทุกตัวอักษร · `tests/unit/test_cleaner_factories.py` ห้ามสร้างเอง
- **ลบของที่ไม่มีใครใช้:** ตัวล้างแบบลบช่องว่างใน `MLLearningSystem.text_processor` + ช่อง `product1_cleaned`/`product2_cleaned` ของ `ProductComparison` (ไม่มีใครอ่าน) · TF-IDF pipeline ที่สร้างตอนเปิดเซิร์ฟเวอร์ (`initialize_pipeline`, ไม่มี router ใช้) — `/api/v1/health` ไม่มีคีย์ `pipeline` แล้ว
- **วัด:** เส้นทาง wizard top-1 **531/595** (รอบสอง 527) · top-3 562 · หมวดหลัก 547 · ตรวจซ้ำ 516 คู่: ทิ้งผิด 0 · พลาดคู่ซ้ำ 0 · ROC-AUC 0.8428 (เท่ารอบสอง) · `test_classification_accuracy.py` 531/595
- เทสต์: pytest 338 ผ่าน · jest ส่วน import/rules 46/46 · `tsc` ผ่าน
- **ข้อสังเกต:** uvicorn `reload=True` เฝ้าไฟล์ `.py` ทั้งรีโปรวม `.scratch/` แก้ไฟล์ระหว่างวัดผลแล้วเซิร์ฟเวอร์ตายเงียบๆ บนเครื่องนี้ ต้องเปิดใหม่

## ✅ Session 10 ธ.ค. 2569 (รอบสอง) — Import Wizard ล้างชื่อตามกฎที่ตกลงกับเจ้าของ + เก็บชื่อเดิมเป็นชื่อสินค้า (branch `feat/import-agreed-cleaner`)

- **ตัวทำความสะอาดตัวเดียว:** `ThaiTextProcessor(keep_identity_marks=True)` ผ่าน `create_import_name_cleaner()` (`src/core/fresh_implementations.py`) · เก็บ `x` ระหว่างตัวเลข (`25*17`→`25x17`), ทศนิยม, `.` หลังอักษรไทย, `/` `:` ระหว่างตัวเลข, `"` นิ้ว, `-` ในรหัส · ทิ้ง `#`, ` - `, `( )`, `/` ระหว่างคำ, `+ , & … !`, `"` ครอบทั้งชื่อ · ค่าตั้งต้น (flag ปิด) ไม่เปลี่ยน ผู้เรียกอื่น (keyword rules, คำพ้อง, เทรน) ได้ผลเดิม
- ใช้ที่ `/api/v1/clean` และ `/import-dedup` (ล้างทั้งฝั่งนำเข้าและฝั่งสตอก + กฎอ่านตัวเลข `classify_pair` เทียบชื่อที่ล้างแล้วทั้งสองฝั่ง เดิมเทียบชื่อสตอกดิบกับชื่อนำเข้าที่ล้างแล้ว) · `classify.py` ไม่แตะ: ทั้งชื่อสินค้าและ keyword ยังผ่านตัวค่าตั้งต้นเหมือนกัน
- **ชื่อสินค้า:** `WizardTab.itemName()` ใช้ `_original_name` (ข้อความเดิมในไฟล์) เป็น `name_th` · ชื่อที่ล้างแล้วอยู่ที่ `metadata.clean_name` และใช้ทำ `embedding` เท่านั้น · `idByName` ยังจับคู่หมวดได้เพราะใช้ `itemName` ตัวเดียวกัน
- **วัดผ่านโค้ดจริง** (`.scratch/import-classify-path/measure_new_code.py`): เส้นทาง wizard top-1 **527/595** (เดิม 525) · top-3 563 · หมวดหลัก 548 · ตรวจซ้ำ 516 คู่ที่คนตัดสิน: ทิ้งผิดอัตโนมัติ **0** · พลาดคู่ซ้ำ **0** · ROC-AUC 0.8428 (เดิม 0.8424) · ผลตรงกับต้นแบบทุกชื่อ (1,032/1,032)
- `test_classification_accuracy.py` ก่อน/หลัง: 531/595 เท่าเดิม (ส่งชื่อดิบ ไม่ผ่าน wizard)
- เทสต์: pytest 312 ผ่าน · jest 359/359 ผ่าน (4 suite ที่พังตอน import เพราะไม่โหลด `.env.local` เป็นของเดิม) · `tsc` ผ่าน · ไม่มี Playwright spec ครอบ wizard จึงไม่ได้รัน e2e
- **ค้าง:** LogReg เทรนจากชื่อดิบ (`category_trainer.py:122-125`) — ถ้าจะให้ชื่อที่ล้างแล้วได้ประโยชน์เต็มต้องเทรนใหม่ (นอกขอบเขตรอบนี้) · ยังไม่ merge/push

## ✅ Session 10 ธ.ค. 2569 — ปิดเอกสารค้างจาก 2 เซสชันที่ส่งต่องาน

- เอกสารส่งต่องานทั้งสองฉบับย้ายมาเก็บที่ `.scratch/handoffs/` (เดิมอยู่ในโฟลเดอร์ temp)
- อัปเดตสูตร Hybrid เป็น LogReg 85% + Keyword/คำพ้อง 15% และตัวเลข 89.2% ใน `AGENTS.md`, `README.md`, `docs/PRD.md`, `docs/api/API_ARCHITECTURE.md`, สกิล `thai-taxonomy-expert` (ทั้งสองสำเนา)
- `docs/architecture/REAL_DATABASE_RELATIONSHIPS.md`: แก้ว่า `middleware.ts` กัน GET ด้วยตั้งแต่ F-001 และแอปไม่ได้ใช้แค่ใน LAN
- แยกรายการ "Recheck 635 รายการ" ออกเป็นงานที่ติดอยู่ (ต้องมีช่องหมวดสำหรับการเรียนรู้ก่อน ดู In Progress)
- `.mcp.json`: socraticode เรียกผ่าน `npx -y socraticode` แทน path ใน `C:\nvm4w\...` ที่หายไปเมื่อเปลี่ยนเวอร์ชัน Node
- **ยังไม่ได้แก้ — รอสืบก่อน:** ฟังก์ชัน SQL `hybrid_category_classification` ยังเป็นสูตร 60/40 และ comment ของมันใน DB เขียน "72% accuracy" (`docs/CONSOLIDATED_SCHEMA.sql` แค่คัดลอกมาจาก migration) ต้องรู้ก่อนว่ายังมีทางไหนเรียกมันอยู่ไหม: ถ้าไม่มี → ลบด้วย migration ใหม่ ถ้ามี (เช่น ตอนนำเข้า) → ความแม่น 89.2% ไม่ได้ใช้กับเส้นทางนั้น · หัวข้อ Data Flow ใน `REAL_DATABASE_RELATIONSHIPS.md` ยังอ้าง Edge Function ที่ลบไปแล้ว รอผลสืบเดียวกัน
- เทสต์: `jest __tests__/rules` 9/9 ผ่าน (`AGENTS.md` 21,041 ไบต์)

## ✅ Session 9 ธ.ค. 2569 — อัปเกรดระบบจัดหมวด (P0 ล้างคีย์เวิร์ด + P1 LogReg/ความเร็ว/สระอำ + P2 คำพ้อง)

1. **P0 — ล้างกฎคีย์เวิร์ดขยะ & แก้สูตร Hybrid (`82.2%` → `87.9%` top-1):**
   - `scripts/prune_toxic_keyword_rules.py --apply`: สำรอง `keyword_rules` ทั้ง 147 แถวลง `backups/keyword_rules_backup_20261209_080544.json`, ปิดใช้งาน (`is_active=false`) `auto_learned` 10 แถว + L0/empty `contains` 4 แถว, คัดคำ `<3` ตัวอักษรและคำแม่นต่ำบน `train` split ออก 56 คำจาก 27 กฎ และสกัด `mined_legacy` ใหม่ด้วย `--source train` (94 กฎ, 553 คำ, กัน `test` 595 รายการ 100%)
   - `src/core/scoring_logic.py` + `src/api/routers/classify.py` + `src/services/taxonomy_service.py`: กรองเฉพาะ L1, เลิกหาร `/max_score` เป็น bounded `min(raw/3.0, 1.0)`, เลิกตัด top-6 embedding, ลด `keyword_weight` เหลือ `0.15`, เพิ่ม `product_stopwords` และใส่ precision/support gate (`precision>=0.85, support>=3`) + auto-refresh cache ใน `learn_from_verified_product()`
   - **วัดผล P0 จริง (`test_classification_accuracy.py`):** **87.9%** (`523/595`) top-1, **92.3%** (`549/595`) top-3, **91.9%** (`547/595`) หมวดหลัก

2. **P1 — เพิ่มหัว Logistic Regression (384-dim) + Pre-tokenize + สระอำ + Cache Reload (`87.9%` → `89.2%` top-1 / `94.5%` top-3):**
   - `src/core/category_classifier.py` + `src/services/category_trainer.py` + `scripts/train_category_classifier.py`: เทรน `LogisticRegression(C=50, class_weight='balanced')` จาก `train` split (`2,508` รายการ, `115` คลาส, `166.2 KB` ใน `model_cache/category_logreg.joblib`) พร้อม L1 centroid cold-start fallback (threshold `0.70`) สำหรับหมวดใหม่ที่ยังไม่เคยเทรน และรองรับ `--include-approved-db` แบบกรอง SKU/ชื่อที่อยู่ใน `test` split ออกอัตโนมัติ
   - `src/core/fresh_implementations.py`: รวมสระอำแยก (`\u0e4d([\u0e48-\u0e4b]?)\u0e32` → `\1\u0e33`) โดยไม่ใช้ NFKC และ pre-tokenize `keyword_rules` ตอนโหลด
   - เพิ่ม `POST /api/v1/cache/reload`, `POST /api/classify/retrain`, `method="logreg"`, และ `taxonomy-app/utils/fastapi-cache.ts` (เรียก reload หลังแก้กฎ/คำพ้องใน Next.js)

3. **P2 — ซ่อม UI คำพ้อง + Curate คำพ้องที่แม่นจริง + Token-Boundary Canonicalizer (`89.2%` top-1 / `94.5%` top-3 คงความแม่นยำ):**
   - `scripts/curate_synonyms.py --apply`: สำรองข้อมูลเก่า (28 lemmas / 97 terms) ลง `backups/synonyms_backup_20261209_081646.json`, ปิดกลุ่มเก่าที่ผิด (`is_active=false`), และเพิ่ม 20 กลุ่มคำพ้อง/คำสะกด/ทับศัพท์ (`57` verified terms, ตัด `duck` ออกจาก `เป็ด` อัตโนมัติเพราะชน `b-duck` บน `train`)
   - `src/core/synonym_canonicalizer.py`: อ่านเฉพาะ `is_active=true` + `is_verified=true` ต่อเข้า Keyword Matching (`classify.py`), Dedup `_calculate_word_overlap` (`ml_feedback_learning.py`), และ `DatabaseService.searchProducts()` (`taxonomy-app/utils/supabase.ts`) โดยไม่แตะข้อความก่อนเข้า Embedding
   - แก้ 2 บั๊กใน `SynonymsPanel.tsx` และ `PUT /api/synonyms/[id]/route.ts`: บันทึก `terms` ที่แก้ไขจริง และแสดงหมวดแม่ > หมวดย่อย L1 ครบทุกหมวดใน dropdown พร้อมสถานะ `is_verified`

4. **ผลตรวจรับรองครบทุกชุดหลังแก้ไขครั้งสุดท้าย (Zero Test-Set Leakage):**
   - **Python (`pytest`, live `uvicorn :8000` + `NO_PROXY`):** **`274 passed, 1 skipped, 2 deselected`** (รวม `test_classification_accuracy.py` 6/6: `89.2% / 94.5% / 91.9%`, `test_category_classifier.py`, `test_sara_am_and_keywords.py`, `test_synonym_canonicalizer.py`, `test_migration_history.py`)
   - **TypeScript (`tsc --noEmit --incremental false`):** **`0` error ใหม่** (เหลือเฉพาะ `2` baseline errors เดิมใน `synonym.integration.test.ts`; รัน `npm run gen:types` ซิงก์ `database.types.ts` & `fastapi.types.ts` แล้ว)
   - **Jest (`jest --ci --watchAll=false`):** **`43/43` unit & rule suites / `356 passed`** (ไม่รวม integration/e2e)
   - **Playwright E2E (`e2e/synonym-management.spec.ts`):** **`6/6 passed`** (ยืนยันแก้ไข `terms` ค้างข้าม reload และ dropdown เลือกหมวด L1 `›`)

---

## ✅ Session 7 ธ.ค. 2569 (รอบสาม) — Go-Live checklist ขั้น 1–3 ทำครบ

- `INTERNAL_API_SECRET` เดิมยาว 6 ตัว (แอปปฏิเสธ → unlock ได้ 500, บันทึกได้ 401) → ตั้งค่าสุ่ม 32 ตัวใน `taxonomy-app/.env.local` แล้ว รหัสผ่าน `/unlock` ของทั้งออฟฟิศเปลี่ยนตาม · ตรวจแล้ว: ไม่มี cookie → 401, รหัสผิด → 401, รหัสใหม่ → 200
- เทสต์ก่อน commit: pytest 252 passed / 7 skipped · jest 352/352 (4 suite ที่ fail เป็น integration เดิมที่ไม่โหลด `.env.local`) · `tsc` 2 error ใน `__tests__/integration/synonym.integration.test.ts` ที่ไม่ได้แก้ในรอบนี้
- Commit `e80edffe` (56 ไฟล์ ไม่รวม `tsconfig.tsbuildinfo`, `supabase/.temp/cli-latest`, `.scratch/` อื่นๆ)
- Backup `20261207_183408` (15 ตาราง, migration `20261207000000`) → zip 50 MB ใน Drive · `-Restore -DryRun` จาก zip ผ่าน จำนวนแถวตรง manifest ครบ 15 ตาราง
- ค้าง: ขั้น 4 (นำเข้าไฟล์จริงล็อตแรก → Verify → POS Export, ตัดสินคู่ 23 + 11) รอไฟล์จริง

## ✅ Session 7 ธ.ค. 2569 (รอบสอง) — Domain Modeling & Go-Live Prep (`/grill-with-docs`)

เตรียมระบบให้พร้อมรับไฟล์ซัพพลายเออร์จริงรอบแรกตามข้อสรุปการสัมภาษณ์ (`/grill-with-docs`):

1. **Domain Glossary, ADR & PRD (`CONTEXT.md`, `ADR 0005`, `docs/PRD.md`):**
   - `CONTEXT.md`: เพิ่มคำศัพท์มาตรฐาน 3 คำ (**บาร์โค้ดสินค้า** รองรับ EAN-13/EAN-8/รหัสหลายรูปแบบ + `alt_barcodes`, **AI Agent Judge** คง `reviewed=false`, **สินค้าพร้อมส่ง POS** เกณฑ์ `approved` + `price > 0` โดย warnings ไม่บล็อก)
   - `docs/adr/0005-shared-office-unlock-gate.md`: บันทึกการตัดสินใจใช้รหัสผ่านกลาง `/unlock` + `supabaseAdmin` (42 RLS policies ของระบบผู้ใช้จึงไม่ได้ใช้จริงโดยตั้งใจ) แทนการสร้าง Supabase Auth
   - `docs/PRD.md`: อัปเดตให้ตรงสถาปัตยกรรมจริง (HNSW, `F-001` แก้แล้ว + ADR 0005, `products.cost`, `.xlsx`, multi-barcode `alt_barcodes`, chunked scan `512`)

2. **รองรับบาร์โค้ดหลายรูปแบบ & หลายบาร์โค้ดต่อ 1 SKU (`alt_barcodes`):**
   - Backend `/import-dedup` (`src/api/routers/internal_match.py`, `src/api/models.py`): เปลี่ยน `_normalize_ean13` เป็น `_normalize_match_barcode` (`^\d{8,14}$` รองรับ EAN-8, UPC-12, EAN-13, GTIN-14) และอ่าน `metadata.alt_barcodes` จากสินค้าสตอก (`matchedBy='barcode_exact'`)
   - Warning (`scripts/backfill_product_evidence.py --apply`): เปลี่ยนจาก `barcode_non_ean13` เป็น `barcode_suspect` (เตือนเฉพาะ `< 5` หลัก หรือรูปแบบ `E+` จาก Excel) → อัปเดต `177` แถว (`barcode_non_ean13=0`, `barcode_suspect=13`, `cost_exceeds_price=18`, backup `.scratch/ticket01/backfill_warnings_refresh_backup.json`)
   - Merge Route (`taxonomy-app/app/api/similarity/resolve/route.ts`): เมื่อกด merge ระบบโอนบาร์โค้ดฝั่งที่ถูกยุบ (`barcode` + `alt_barcodes`) ไปเก็บใน `kept.metadata.alt_barcodes` (หรือโปรโมตเป็นหลักถ้าตัวหลักยังว่าง) พร้อมอัปเดตข้อความ UI (`DeduplicationStep.tsx`, `ColumnMappingStep.tsx`, `DeduplicationTab.tsx`)

3. **Data Operations & Retrain ML พร้อม Go-Live:**
   - **Undo 11 คู่ราคาเท่ากันที่ EAN-13 ต่างกัน (`scripts/undo_risky_merges_batch.py --mode same-price --apply`):** เปิดคืนครบ `11` คู่ (`reopened_matches=11`, `restored_products=10`, backup `.scratch/ticket01/undo_11_same_price_backup.json`) → `products`: `approved=3,058`, `duplicate=45`; `similarity_matches`: `reviewed=true` เหลือ **`529`**, `resolved_action='merge'` = `46`, `LEAST/GREATEST` = `0`
   - **Archive ชุดทดลอง `import_wizard` เก่า (`scripts/archive_test_import_batch.py --apply`):** เก็บคลังแบบไม่ทำลาย (`status='rejected'`, `metadata.source='import_wizard_archived_test'`, `backup` ที่ `.scratch/ticket01/archive_test_import_backup.json`) ครบ `304` รายการ → `pending_review_category=0`, `pending_review_dedup=0`, `POS Export`: `total=0`, `blocked.total=0`
   - **Retrain ML (`POST /api/v1/learn/retrain`):** ฝึก `model_cache/feedback_model.joblib` ใหม่หลังล้าง 23+11 คู่ที่ผิดออก (`total_samples=407`: `325` train / `82` test, `test_accuracy=91.46%`, `cv_mean=88.48% ± 6.25%`, `average_confidence=88.77%`, SHA256: `0536320C5D384377E93EB50749A6DDA62FC73B486689970FCF3A916FEA919698`)

4. **ผลตรวจรับรองหลังแก้ไขทั้งหมด:**
   - **Python (`pytest -q`, live `uvicorn :8000`):** **`252 passed, 7 skipped, 2 deselected`** (`exit 0`, SHA256 โมเดลคงเดิม)
   - **TypeScript (`npx tsc --noEmit --incremental false`):** **`0` error ใหม่** (เหลือเฉพาะ `2` baseline errors เดิมใน `synonym.integration.test.ts`)
   - **Jest (`npx jest --ci --watchAll=false`):** **`43/47 suites / 352 passed`** (+ `4` suite เดิมที่ขาด `.env.local`, `AGENTS.md` = `20,876` B ≤ `22,000`)
   - **Live Security + Playwright (`npx playwright test --reporter=list`):** ไม่มี cookie ยิง `/api/supabase/*` & `/api/fastapi/*` คืน **`401`**, `/api/pos-export` (`total=0`, `blocked.total=0`), Playwright ผ่าน **`43/43` (`6/6` specs)** และ `E2E_*` ค้าง = **`0`**

---

## ✅ Session 7 ธ.ค. 2569 — แผน 4 แพ็กเกจปิดช่องโหว่ระบบครบวงจร (Security F-001, `cost`/HNSW/Backfill/Undo 23 Merges, `.xlsx`/Evidence/Merge Guard UI, Playwright E2E & Docs Sync)

1. **Package 1 — Security (`F-001` & `/unlock`):**
   - `taxonomy-app/utils/internal-auth.ts`: เพิ่ม `MIN_SECRET_LENGTH = 16` และ `getConfiguredSecret()` ปฏิเสธค่าว่าง / `'dev-secret-do-not-use-in-prod'` / secret ที่สั้นกว่า 16 ตัวอักษร
   - `taxonomy-app/app/api/unlock/route.ts`: ใช้ `getConfiguredSecret()` และตั้ง `secure: isHttps` อัตโนมัติเมื่ออยู่บน HTTPS (`x-forwarded-proto` / `https:`)
   - `taxonomy-app/middleware.ts`: ถอดข้อยกเว้น `SAFE_METHODS` / `GATED_READ_PATHS` — บังคับ Session Cookie สำหรับ**ทุก Request ภายใต้ `/api/*`** (ทั้ง GET และ non-GET รวมถึง `/api/supabase/*` และ `/api/fastapi/*`) ยกเว้น `/api/unlock` และ `/api/lock`
   - ปรับ `__tests__/api/pos-export.test.ts` ให้ตรวจ `middleware(GET /api/pos-export)` คืน `401` จริง (แทนการเช็ก `GATED_READ_PATHS`)
   - ⚠️ หมายเหตุปฏิบัติการ: ขณะรัน E2E พบว่า `npm run dev` ปฏิเสธ `INTERNAL_API_SECRET` เดิมใน `taxonomy-app/.env.local` (`missing, disallowed, or shorter than minimum length`) — ผู้ใช้ต้องตั้งค่า `INTERNAL_API_SECRET` ความยาว `>= 16` ตัวอักษรใน `.env.local` ก่อนรันใช้งานจริง

2. **Package 2 — Database (`cost` + `HNSW`) & Backfill / Undo 23 Merges:**
   - Migration `20261207000000_add_product_cost_and_hnsw_indexes.sql` (`npx supabase migration up --local` `exit 0`, `schema_migrations` = `(33, '20261207000000')`): เพิ่มคอลัมน์ `products.cost` (`numeric`) และสลับดัชนี `products_embedding_idx` + `taxonomy_nodes_embedding_idx` จาก `ivfflat` เป็น `USING hnsw (embedding vector_cosine_ops) WITH (m='16', ef_construction='64')` (`0` `ivfflat`)
   - `scripts/backfill_product_evidence.py --apply`: อัปเดต `3,507` แถว (`3,103` legacy + `404` `import_wizard`, backup ที่ `.scratch/ticket01/backfill_backup.json`) → `products` (`total=3,507`: `approved=3,049`, `pending_review_category=304`, `rejected=100`, `duplicate=54`) มี `price=3,405`, `cost=1,997`, `barcode=1,687`, `unit_name=404`, `data_warnings=195` (`cost_exceeds_price=18`, `barcode_non_ean13=177`)
   - `scripts/undo_risky_merges_batch.py --apply`: คืน **`23`** คู่ merge เสี่ยงที่ต่างทั้ง EAN-13 และราคาขาย (`reverted_reason='different_ean13_and_price'`, ครอบคลุม `21` unique `removed_product_id`; backup ที่ `.scratch/ticket01/undo_23_merges_backup.json`) → `similarity_matches` `reviewed=true` ลดจาก `563` → **`540`**, `resolved_action='merge'` = `57`, `'keep_both'` = `24`, `LEAST/GREATEST` duplicates = **`0`** · อีก `11` คู่ราคาเท่ากันบันทึกให้คนตรวจที่ [`.scratch/ticket01/same_price_11_barcode_diff_review.md`](../.scratch/ticket01/same_price_11_barcode_diff_review.md)

3. **Package 3 — End-to-End `.xlsx` / Price-Barcode Evidence / Merge Guard / Verify Pagination & Batch:**
   - **Backend (`src/api/`):** เพิ่ม `POST /api/v1/import/parse-spreadsheet` (`import_parse.py`, รองรับ `.xlsx` ≤10 MB), `find_cosine_pairs_chunked` (`chunk_size=512`) + `_DEDUP_ENCODE_LOCK` + ฟิลด์ `price_a/b`, `cost_a/b`, `barcode_a/b`, `warnings_a/b` ใน `InternalDuplicatePair`, และจับคู่ EAN-13 ตรงเป๊ะ (`matchedBy='barcode_exact'`) + `oldCost`/`oldBarcode` ใน `/import-dedup`
   - **Types (`ADR 0004`):** ซิงก์ `database.types.ts` และ `fastapi.types.ts` ครบทุกฟิลด์ใหม่, เพิ่ม `Product.cost` (`types/index.ts`) และ `WizardItem` `cost`/`sku`/`barcode`/`unit_name`/`_old_barcode`/`_old_cost`/`_matched_by` (`types/import.ts`)
   - **Import & Data Quality UI:**
     - `UploadAndMappingStep.tsx` + `ColumnMappingStep.tsx` + `DataCleaningStep.tsx` + `DeduplicationStep.tsx` + `WizardTab.tsx` + `/api/import/commit`: รองรับ `.xlsx`, แยกคอลัมน์ `barcode`/`cost`/`unit_name` จาก `sku`/`price`, จับคู่ EAN-13 + แสดงป้าย `"ตรงบาร์โค้ด EAN-13"` + หลักฐานสองฝั่ง, บันทึก `sku`/`barcode`/`price`/`cost`/`unit_name` ลง `products`, และแก้ทางเดินเมื่อ `newItems.length === 0`
     - `DeduplicationTab.tsx`: แสดงราคาขาย/ต้นทุน/บาร์โค้ด/`warnings` ทั้งฝั่ง A และ B พร้อม confirmation modal (`merge-confirm-modal`) เตือนก่อนกดยุบรวม (ทั้งคลิกและคีย์ลัด `[A]`/`[D]`) เมื่อบาร์โค้ดหรือราคาต่างกัน
     - `VerifyTab.tsx` + `/api/verify`: เพิ่ม pagination `.range()` (`20`/หน้า), แสดงหลักฐาน, แก้ไข `price`/`unit_name`/`barcode` inline, และ `batch_confirm_category` · `RecheckTab.tsx`: โหลดหมวดย่อย `"หมวดหลัก > หมวดย่อย"`

4. **Package 4 — Playwright E2E Cleanup & Docs Sync:**
   - ลบ E2E specs ที่ล้าสมัย `4` ไฟล์ (`import-single-column.spec.ts`, `import-validation.spec.ts`, `import-workflow.spec.ts`, `taxonomy-management.spec.ts`) และเพิ่ม `2` ไฟล์ใหม่ (`import-to-pos.spec.ts`, `taxonomy-tree.spec.ts`) · คงงาน `pos-export` ครบถ้วน
   - ปรับเอกสารหลักให้ตรงระบบจริง: `AGENTS.md` (`20,876` bytes ≤ 22,000), `docs/api/api-reference.md`, `docs/api/API_ARCHITECTURE.md`, [ตั๋ว 01](../.scratch/dedup-evidence-and-ml-filter/issues/01-price-barcode-evidence.md) (`resolved`), และ `docs/CURRENT_STATUS.md`

5. **ผลตรวจครบทุกชุดหลังแก้ไขครั้งสุดท้าย:**
   - **Python (`pytest -q`, cold `uvicorn :8000` + `NO_PROXY`):** **`249 passed, 7 skipped, 2 deselected`** (`exit 0`, รวม `test_migration_history.py`, `test_reviewed_means_human.py`, `test_internal_scan.py`, `test_import_parse_xlsx.py`, `test_internal_scan_chunked_and_barcode.py`, `test_backfill_product_evidence.py`, `test_undo_risky_merges_batch.py`)
   - **TypeScript (`npx tsc --noEmit --incremental false`):** **`0` error ใหม่** (เหลือเฉพาะ `2` baseline errors เดิมใน `__tests__/integration/synonym.integration.test.ts`)
   - **Jest (`npx jest --ci --watchAll=false`):** **`43/47 suites / 350 passed`** (+ `4` suite เดิมที่ขาด `.env.local`, ไม่มี failure อื่น)
   - **Playwright E2E (`5` specs UI/DB non-FastAPI, `--reporter=line` + ephemeral session secret):** **`40/40 passed`** (`accessibility` 28/28, `import-to-pos` 2/2, `recheck-legacy` 3/3, `synonym-management` 6/6, `taxonomy-tree` 1/1; หมายเหตุ `dedup-scan.spec.ts` ไม่ได้รันต่อในรอบสุดท้ายเพราะปิด `:8000` แล้ว)

---

## ✅ Session 6 ธ.ค. 2569 (รอบสอง) — AI Agent Judge แทนคน (`< 5%`), เชื่อมผล UI/API, Backup โมเดล & อัปเดตเอกสารหลัก ([ตั๋ว 04](../.scratch/dedup-evidence-and-ml-filter/issues/04-llm-judge-ambiguous-pairs-colab.md))

ส่ง Zero-Tool Blind Subagent Judge (`judge-cal-*`, `judge-test-*`, `judge-stk-*`, `judge-imp-*`, `judge-uns`) ตัดสินคู่สินค้าก้ำกึ่งแทนการรอ Colab:
- **1. วัดผล Blind Evaluation ขั้นที่ 1 (`dedup_test`, `n=91` คู่, `seed=20261206`, 3 subagents / `0` non-`post_message` tool calls):**
  - ผ่าน Gate (`F1 > 0.549` และ `high`-confidence `>= 95.0%`): `Precision = 1.0000`, `Recall = 0.8500`, **`F1 = 0.9189`**, `Accuracy = 96.70%` (`TP=17, FP=0, TN=71, FN=3`)
  - กลุ่มมั่นใจสูง (`confidence == "high"`): **`100.00%` (`78/78`)**, Wilson 95% CI `[95.31%, 100.0%]`, Clopper-Pearson 95% CI `[95.38%, 100.0%]`, **Coverage = `85.71%`** (`78/91`, เหลือส่งคน `13` คู่) — [step1_benchmark_report.md](../.scratch/agent-judge/step1_benchmark_report.md)
- **2. ส่งตัดสินคิวจริง 3 คิว (`12` subagents / `0` non-`post_message` tool calls ตาม `step2_transcript_audit.json`):**
  - **คิวสแกนสตอก (`250` คู่ที่ `>= 0.90`, Model B):** ยืนยันซ้ำ `24` / คนละสินค้า `168` / ก้ำกึ่งถึงคน `58` (`23.2%`; `20` dup low + `38` diff low — คัดกรองออกให้คนได้ **`76.8%`**)
  - **คิวนำเข้า `404` รายการ ([`import_404_judgments.json`](../.scratch/agent-judge/import_404_judgments.json)):**
    - `argmax_65 (T_low>=0.80)` (`16.09%`): ลดงานคนเหลือ **`16/404` (`3.96%` < 5% PASS)** · high-conf ตรงเฉลยคน `29/29` (`100.00%`), evaluated `36` (`97.22%`)
    - `argmax_76 (T_low>=0.75)` (`18.81%`): ลดงานคนเหลือ **`17/404` (`4.21%` < 5% PASS)** · high-conf ตรงเฉลยคน `30/30` (`100.00%`), evaluated `37` (`97.30%`)
    - `topk_82 (T_low>=0.80)` (`20.30%`): เหลือ **`22/404` (`5.45%`)** · `30/30` high-conf (`100%`) · `topk_117 (T_low>=0.75)` (`28.96%`): เหลือ **`30/404` (`7.43%`)** · `31/31` high-conf (`100%`)
  - **คิว `unsure` `23` คู่พร้อมหลักฐานราคา/ต้นทุน/บาร์โค้ด (`judge-uns`):** คนละสินค้า `17` (`high_different`), ยืนยันซ้ำ `0` (`high_duplicate`), ยังก้ำกึ่ง `6` (`low_still_uncertain`) — [unsure_23_verdicts.md](../.scratch/agent-judge/unsure_23_verdicts.md)
- **3. บันทึกลง PostgreSQL (`scripts/apply_agent_dedup_judgments.py --apply`):**
  - คง `reviewed = true` เฉพาะคนเท่านั้น (**`563` แถวเป๊ะ** ไม่เพิ่มไม่ลด, `unordered_dup_count = 0`)
  - เก็บคำเดาเครื่องใน `metadata.agent_judge` (`reviewed = false`): จาก `256` คู่อันดับไม่สนทิศ ข้ามแถวคนตัดสินแล้ว `4`, อัปเดตแถวเปิด `252` (`different/high=177`, `duplicate/high=24`, `uncertain/low=51`), `algorithm='agent_judge_v1'` = `211` → DB รวม `similarity_matches = 2,089` แถว (`agent_judge = 252` แถว)
- **4. เชื่อมเข้า FastAPI, UI & Types (`ADR 0004`):**
  - `src/api/models.py` + `src/api/routers/internal_match.py`: เพิ่ม `fetch_similarity_match_state` แบ่งหน้า `.order("id").range(...)` (พ้นเพดาน 1,000 แถว), แนบ `agent_verdict` / `agent_confidence` / `agent_reason` และตัวนับ `agent_*_count` โดยคงลำดับ `(DUPLICATE, -similarity)`
  - `taxonomy-app/components/data-quality/DeduplicationTab.tsx`: เพิ่มสรุปยอด `AI Agent คัดกรองแล้ว`, ปุ่มกรอง 5 กลุ่ม (`แสดงทั้งหมด`, `เฉพาะคู่ที่ต้องดู`, `AI ยืนยันซ้ำ`, `ก้ำกึ่ง`, `AI ว่าคนละชิ้น`), คอลัมน์ `AI Agent วินิจฉัย` และการ์ดเหตุผลบน Step 4
  - แก้ `taxonomy-app/supabase/config.toml:90` (`[inbucket]` → `[local_smtp]`) แล้วทดสอบ `npx supabase gen types typescript` (`supabase@3.5.0`) ผ่าน `exit 0` (`types/database.types.ts` และ `types/fastapi.types.ts` บน `HEAD` ซิงก์ตรงกันและผ่าน `type-drift.test.ts`)
- **5. Backup & เอกสาร:**
  - `scripts/backup_db.ps1` (UTF-8 BOM `EF BB BF`, `0` parse errors): เพิ่ม `feedback_model.joblib` (`602,220` B) เข้า `$SECRETS`, เพิ่ม `model_artifacts` SHA256 ใน `_manifest.json`, ซิงก์ `minilm-thai-products-v1` ไป Google Drive (`10` ไฟล์, `model.safetensors` `470,637,416` B) พร้อม TCP `psycopg2` fallback · ชุดล่าสุดบนดิสก์/Drive คือ `20261206_220857_check-products.zip` (`43,222,451` B ≈ `41.2 MB`, `similarity_matches: 2,089`, ครบไฟล์แตกจาก `-Restore -DryRun`) · หมายเหตุ: การรัน `backup_db.ps1` รอบใหม่หลัง `--apply` รอบสองติดข้อจำกัด Sandbox นอก workspace ให้ผู้ใช้รันเองหลังจบงาน
  - ปรับเอกสารหลักให้ตรงระบบจริง: `README.md`, `docs/PRD.md`, `docs/INDEX.md`, `docs/api/API_ARCHITECTURE.md`, `docs/api/api-reference.md` (คงส่วน `pos-export` เดิมครบ)
- **6. ผลตรวจครบทุกชุดหลัง `--apply` รอบล่าสุด (รับรองอิสระใน `.scratch/agent-judge/verifier_report.md`):**
  - ตรวจ `transcript.jsonl` ครบทั้ง **`17/17`** subagents (`judge-cal-1..2`, `judge-test-1..3`, `judge-stk-1..7`, `judge-imp-1..4`, `judge-uns`): **`0`** non-`post_message` tool calls และ `killed: true` ครบทุกตัว
  - `pytest` (FastAPI `:8000` จริง): **`235 passed, 7 skipped, 2 deselected`** (`exit 0`)
  - `npx tsc --noEmit --incremental false`: **0 error ใหม่** (เหลือ 2 error เดิมใน `synonym.integration.test.ts`)
  - `npx jest --ci --watchAll=false`: **`41/45 suites / 320 passed`** (+4 suite เดิมที่ขาด `.env.local`) · targeted (`__tests__/rules`, `pos-export*`, `deduplication-tab-agent.test.tsx`): **`5/5 suites / 48/48 passed`**
  - Playwright `e2e/dedup-scan.spec.ts`: **`3/3 passed`** (`24.2s`, รวม `375px` ไม่มีแถบเลื่อนแนวนอน)
  - `feedback_model.joblib` SHA256 คงเดิมไม่เปลี่ยนแปลง (`3DAA960A96F04364F9F3722D503EBDF055B102DDF2D397EAD2DCE7B8032CAB1D`) · งาน `pos-export` (รวมถึง `docs/api/api-reference.md` และ `PosExportBlocked`) คงเดิมครบถ้วน

---

## ✅ Session 6 ธ.ค. 2569 — ปิดตั๋ว 05, 06, 07 ตามมติ Swarm: แยกโมเดลตรวจซ้ำ, แก้จัดอันดับคิว & top-K, เทรน ML สด, และลบ `/file-dedup`

ลงมือตามข้อเสนอที่ [`.scratch/swarm-dedup/summary.md`](../.scratch/swarm-dedup/summary.md) ครบทั้ง 3 ตั๋ว:
- **ตั๋ว 05 (แยกโมเดลตรวจซ้ำ + top-K + preprocessing ตรงกัน):**
  - เพิ่ม `DEDUP_EMBEDDING_MODEL_PATH` (`initialize_dedup_embedding_model` ใน `src/api/dependencies.py`, ค่าตั้งต้น `paraphrase-multilingual-MiniLM-L12-v2`, 384-dim guard) แยกจากโมเดลจัดหมวด (`minilm-thai-products-v1`) พร้อมสถานะ `dedup_embedding_model` ใน `/api/v1/health`
  - `/scan-internal` และ `/import-dedup` (`src/api/routers/internal_match.py`) ใช้ `ThaiTextProcessor(remove_all_spaces=False)` ตรงกันและ cache เวกเตอร์ฝั่งสตอกใน RAM (`encode_dedup_texts`) · `/import-dedup` เปลี่ยนจาก `np.argmax` เป็น `select_best_import_candidate` (คัด top-20 ที่ไม่ติด `DIFFERENT` โดยให้สิทธิ์ `DUPLICATE` ก่อน — แก้กรณี `ถาดกลมเลส32cm` และ `มีด199 kw` จับตรงตัว `0.9797`/`0.9273` `duplicate`)
  - แก้ `scripts/reembed_all_products.py` เป็น `remove_all_spaces=False` และ re-embed `products.embedding` ครบ `3,028/3,028` แถว
  - ปรับค่าตั้งต้น `scanThreshold` เป็น `0.90` (`DeduplicationTab.tsx`, `ScanInternalRequest`) — สแกนจริงที่ `0.90` ลดคิวคนดูจาก `1,411 → 250` คู่ (`0.515s`)
- **ตั๋ว 06 (ML ตรวจซ้ำใช้คะแนนสด + เลิกผลักคู่ลงท้ายเพดาน `limit`):**
  - `ContinuousLearningSystem._fetch_training_data()` กรองเฉพาะคู่ `NEEDS_JUDGMENT` (`441` แถว) และคำนวณ cosine สดจาก dedup embedding model (`remove_all_spaces=False`)
  - `/scan-internal` เรียง `PairVerdict.DUPLICATE` ขึ้นก่อน แล้วตามด้วย `-similarity` (ML แสดงเป็นป้ายข้อมูลเท่านั้น ไม่ดันคู่ซ้ำจริงตกเพดาน `limit=100`)
  - `classifyDedupBucket` (`taxonomy-app/utils/price.ts`) ถอดกิ่ง `mlPrediction === 'similar'` ที่ `< 0.80` ออก
  - เทรน `model_cache/feedback_model.joblib` ใหม่ 1 รอบ (`POST /api/v1/learn/retrain`): `total_samples=441`, `test_accuracy=91.01%`, `cv_mean_accuracy=90.03% ± 6.38%`, `average_confidence=87.93%` (SHA256: `3DAA960A96F04364F9F3722D503EBDF055B102DDF2D397EAD2DCE7B8032CAB1D`, `602,220` bytes)
- **ตั๋ว 07 (ลบ dead route `/api/v1/match/file-dedup`):**
  - ลบ `/api/v1/match/file-dedup`, `parse_csv`, `FileDeduplication*` ใน FastAPI และ `taxonomy-app/types/index.ts` (คง `ProductMatchResult` ไว้ให้ `/import-dedup`), ลบโฟลเดอร์ว่าง `taxonomy-app/supabase/functions/`, regenerate `types/fastapi.types.ts` ด้วย `openapi-typescript`, อัปเดต `docs/api/api-reference.md` และ `docs/adr/0002-numeric-veto-before-ml-matching.md` · ยืนยัน `POST /file-dedup` คืน `404`
- **ตรวจครบทุกชุดหลังแก้:**
  - `tests/integration/test_classification_accuracy.py` (`--source train`): **6/6 passed** (`82.2%` top-1 หมวดย่อย `489/595`, `92.3%` top-3 `549/595`, `87.4%` หมวดหลัก `520/595` — คืน `--source all` แล้ว)
  - `pytest` ทั้งชุด (FastAPI `:8000` จริง): **231 passed**, 7 skipped, 2 deselected (`feedback_model.joblib` SHA256 ไม่เปลี่ยนระหว่างเทสต์)
  - `npx tsc --noEmit`: เหลือ 2 error เดิมใน `synonym.integration.test.ts` (0 error ใหม่) · `npx jest --ci`: **40/44 suites / 318 tests passed** (+4 suite เดิมที่ขาด `.env.local`)
  - Playwright `e2e/dedup-scan.spec.ts`: **3/3 passed** (`52.1s`, 375px ไม่มีแถบเลื่อน)

---

## ✅ Session 30 พ.ย. 2569 (รอบสอง) — ปิดตั๋ว 02: ML ไม่ซ่อนคู่สินค้าจากคนอีก

ตัดสินผ่าน grilling 7 ข้อ (บันทึกท้าย [ตั๋ว 02](../.scratch/dedup-evidence-and-ml-filter/issues/02-ml-filter-hides-duplicates.md)) แล้วทำครบ:
- **หน้าตรวจซ้ำ:** เลิกซ่อนคู่ที่ ML เดาว่าคนละชิ้น (เดิมซ่อน 216/250 รวมของซ้ำที่คนยืนยันแล้ว) — ติดป้ายและเรียงท้ายแทน · กล่องสรุป "แสดง N จาก M คู่" + ปุ่มสแกนใหม่ให้ครบ + จำนวนแต่ละชั้นของคิว
- **ขั้นนำเข้า:** `/import-dedup` เลิกทิ้งคู่ที่ ML ว่าต่าง (เคยกลายเป็น "ของใหม่" โดยไม่มีคนดู) ส่งต่อให้ `classifyDedupBucket` · `/file-dedup` ไม่แตะ → ตั๋ว 07
- **เทสต์ไม่แตะโมเดลจริงอีก:** `test_ml_e2e.py` เคยยิง `POST /learn/retrain` 4 ครั้งต่อรอบ ทับ `model_cache/feedback_model.joblib` — ย้ายเป็น unit test (DB จำลอง + `tmp_path`) พร้อมเทสต์กันไม่ให้กลับมา
- **Type:** `ScanTaskStatusResponse.result` เป็น `ScanInternalResponse` · หน้าจอใช้ `InternalDuplicatePair` จาก `types/` · regenerate เฉพาะ `fastapi.types.ts`
- **ตรวจ:** pytest ทั้งชุด **225 passed** / 7 skipped (FastAPI จริง, `feedback_model.joblib` ไม่เปลี่ยน) · jest **311 passed** (+4 suite เดิมที่ล้มเพราะ `.env.local`) · tsc เหลือ 2 error เดิม · Playwright `e2e/dedup-scan.spec.ts` **3/3** (อ่านอย่างเดียว, 375px ไม่มีแถบเลื่อน, console ไม่มี error)
- ⚠️ **เจอระหว่างตรวจ — embedding ใหม่ทำให้เกณฑ์สแกนเปลี่ยนความหมาย:** ที่ 0.90 เหลือให้คนดู **1,411** คู่ (เดิม 250; หมวดเดียวกัน 1,400) · ที่ 0.95 เหลือ 396 · ผู้ใช้ให้คงคำตัดสินและทำ [ตั๋ว 05](../.scratch/dedup-evidence-and-ml-filter/issues/05-remeasure-score-thresholds.md) ต่อ
- ⚠️ **`npm run gen:types` ครึ่ง DB พัง:** `npx supabase` ดึง CLI 3.4.0 ซึ่งไม่รับ `[inbucket]` ใน `supabase/config.toml` แล้ว (ต้องเปลี่ยนเป็น `local_smtp`) — ยังไม่แก้ เพราะกระทบ `supabase start` ของ stack ที่รันอยู่
- ตั๋วใหม่: 05 วัดเกณฑ์ใหม่ (ทำก่อน 04) · 06 เทรน ML ใหม่ด้วยคะแนนจาก embedding ปัจจุบัน · 07 เก็บหรือลบ `/file-dedup`

---

## ✅ Session 29–30 พ.ย. 2569 — Fine-tune โมเดล Embedding ภาษาไทย (Colab 384-dim) & เปิดใช้งานจริงบน Local DB

- **เตรียมข้อมูลแบบ Zero-Leakage (`scripts/prepare_colab_finetune_data.py`):**
  - แยกชุดจัดหมวดจาก `src/utils/legacy_dataset.py` (`seed=42`): train `2,496` (ตัดชื่อที่ซ้ำกับ test ออก 12 รายการ) / held-out test `595` (ตรงกับ `test_classification_accuracy.py`)
  - แยกชุด dedup (`ThaiTextProcessor(remove_all_spaces=True)`, ตัด `unsure` และคู่เหมือนหลังตัดช่องว่าง, deduplicate สมมาตร): train `314` คู่ (ซ้ำ 63 / คนละสินค้า 251) / held-out test `91` คู่ยาก (ซ้ำ 20 / คนละสินค้า 71)
- **ผล Fine-tune บน Google Colab (`sentence-transformers 5.7.0`, `paraphrase-multilingual-MiniLM-L12-v2`, คง `384-dim`):**
  - **จัดหมวด (Embedding ล้วน — Name-Text, 595 รายการ):** Top-1 หมวดย่อย `22.86% → 83.36%` (+60.50%) · Top-3 `34.62% → 90.42%` · หมวดหลัก `35.46% → 87.39%`
  - **จัดหมวด (Train-Centroid, 595 รายการ):** Top-1 หมวดย่อย `52.94% → 85.55%` (+32.61%) · Top-3 `69.58% → 91.43%` · หมวดหลัก `66.89% → 90.42%`
  - **ตรวจซ้ำ (91 คู่ยากที่กฎตัวเลขเงียบ):** ROC-AUC `0.7711 → 0.8106` · mean diff `0.8092 → 0.7009` (Gap `0.1358 → 0.2324`) · F1@0.95 `0.4583 → 0.5490`
  - เก็บไฟล์ต้นฉบับและ `eval_report.json` ที่ `D:\ไดรฟ์ของฉัน\colab-check-products\models\minilm-thai-products-v1\` และคัดลอกเข้า `model_cache/minilm-thai-products-v1/` (gitignored)
- **การเชื่อมต่อเข้าโค้ด & ความเข้ากันได้:**
  - `src/core/advanced_models.py`: รองรับการโหลดโฟลเดอร์โมเดลในเครื่องแบบ `local_files_only=True`
  - `src/api/dependencies.py`: เพิ่ม `EMBEDDING_MODEL_PATH` พร้อมบังคับตรวจมิติ `384-dim` และ error ทันทีถ้าพาธไม่พบ
  - `scripts/reembed_taxonomy_nodes.py`: สคริปต์ re-embed หมวดหมู่รองรับโหมด `name` / `name_with_parent` / `keywords` / `centroid` พร้อม backup และ `--revert`
  - อัปเกรด `.venv` เป็น `sentence-transformers 6.3.0` + `transformers 5.24.1` + `zstandard 0.25.0` (cp314) · `pytest tests/unit/` ผ่าน **188/188**
- **ผลวัดจริงบนระบบ Hybrid 60/40 (30 พ.ย. — Supabase + FastAPI จริง, กฎ `mined_legacy --source train`, 595 รายการ):**
  - **Top-1 หมวดย่อย:** `72.3% → 82.2%` (**489/595**, +9.9%)
  - **Top-3 หมวดย่อย:** `77.1% → 92.3%` (**549/595**, +15.2%)
  - **Top-1 หมวดหลัก:** `80.3% → 87.4%` (**520/595**, +7.1%)
  - `tests/integration/test_classification_accuracy.py` ผ่าน **6/6** และปรับ baseline ในเทสต์ขึ้นตามกฎข้อ 6 แล้ว
- **เปิดใช้งานถาวรในเครื่อง:**
  - Re-embed `taxonomy_nodes` ทั้ง **134** แถว (`--mode centroid`, สำรองของเดิมไว้ที่ `.scratch/taxonomy_embeddings_backup.json`) และสินค้า `approved` ทั้ง **3,028** แถว (`scripts/reembed_all_products.py`)
  - คืนกฎ `mined_legacy --source all` (98 หมวด) สำหรับใช้งานจริง และเพิ่ม `EMBEDDING_MODEL_PATH=model_cache/minilm-thai-products-v1` ใน `taxonomy-app/.env.local`

---

## ✅ Session 21 ต.ค. 2569 — สคริปต์ backup/restore สำหรับย้ายเครื่อง

`scripts/backup_db.ps1` เขียนใหม่ทั้งไฟล์ ตัวเดิมไม่เคยถูกรัน (ไม่มีโฟลเดอร์ `D:\product_checker\backups`) และถ้ารันก็ได้ข้อมูลไม่ครบ: แบคอัพแค่ 3 ตาราง (ไม่มี `keyword_rules`, `taxonomy_nodes`, `similarity_matches`), พอร์ตผิด (`54322`), restore ไม่ปิด trigger
- **Backup:** `pg_dump --data-only --schema=public --disable-triggers` ทุกตาราง (ใช้ user `supabase_admin` เพราะ `postgres` ไม่ใช่ superuser) + `_manifest.json` เก็บจำนวนแถวจริงและ migration version
- **Restore:** transaction เดียว TRUNCATE → โหลด → เทียบจำนวนแถวกับ manifest ถ้าไม่ตรงก็ ROLLBACK · ไม่ยอมทับ DB ที่มีข้อมูลถ้าไม่ใส่ `-Force` · ไม่ยอม restore ถ้า migration version ไม่ตรง · `-DryRun` ใช้ตรวจว่าไฟล์ใช้ได้แล้ว ROLLBACK
- **ผลทดสอบกับ DB จริง:** backup 15 ตาราง 56.3 MB · DryRun ผ่านใน 6 วินาที (`audit_logs` 7,017 = 7,017 แสดงว่า trigger ไม่ได้ยิงระหว่างโหลด) · ไม่ใส่ `-Force` → ปฏิเสธ · manifest ที่แก้ให้ผิด → ROLLBACK แล้ว `products` ยังมี 3,507 แถวเท่าเดิม
- **ยังไม่ได้ทดสอบ:** restore ลง DB ใหม่บนเครื่องอื่นจริง
- **ไฟล์ที่ไม่อยู่ใน git และไม่อยู่ใน DB:** `taxonomy-app/.env.local` (`INTERNAL_API_SECRET`) และ `~/.cloudflared/` ทั้งโฟลเดอร์ ส่วน storage bucket ว่างอยู่
- **(8 พ.ย.) ขึ้น Google Drive:** ทุกครั้งที่ backup สคริปต์จะ zip ข้อมูล + manifest + รหัสลับสองตัวข้างบน (เจ้าของตัดสินใจให้เอารหัสลับขึ้นด้วย) ไปวางที่ `D:\ไดรฟ์ของฉัน\backup-check-products\` ซึ่ง Google Drive for Desktop ซิงก์ขึ้นคลาวด์ บน Drive เก็บไว้ 5 ชุดล่าสุด · `-RestoreFile <zip>` จะแตก zip แล้วคืนรหัสลับเฉพาะตัวที่เครื่องนั้นยังไม่มี (ไม่ทับของเดิม) · ทดสอบแล้ว: zip 18.6 MB, hash ของรหัสลับใน zip ตรงกับต้นฉบับ, DryRun จาก zip ผ่านครบ 15 ตาราง · ยังไม่ได้ทดสอบขั้นคืนรหัสลับลงเครื่องที่ยังไม่มีไฟล์ (เครื่องนี้มีอยู่แล้ว เลยไม่ได้ copy)

---

## ✅ Session 11 ต.ค. 2569 — ตรวจสอบระบบ API, สัญญาประเภท (Types), และเอกสารทั้ง 5 ชั้น (API Audit & SSOT Strategy)

### 1) ตรวจสอบความถูกต้องและสอดคล้องของ API ทั้ง 5 ชั้น (103 รายการ ข้าม 8 มิติ)
- **ครอบคลุม 103 รายการ:** ชั้นที่ 1 FastAPI (24 endpoints), ชั้นที่ 2 Next.js Route Handlers (25 routes), ชั้นที่ 3 Supabase Edge Functions & WS (10 รายการ), ชั้นที่ 4 Client-side PostgREST Direct Calls (44 queries), และชั้นที่ 5 Documentation Claims (16 phantom endpoints / claims ที่อ้างในเอกสาร)
- **ผลการตรวจ 8 มิติ:** ตรวจสอบครบทุกมิติ (URL Path, Boundary Contract, HTTP Method, Runtime Errors, Dead Code, Payload Typing, Latent Failures/RLS, Documentation) ไม่มีช่องว่างค้างคา (0 pending cells ใน `matrix.md`)
- **สรุปข้อค้นพบ 31 ข้อ (`findings.md`):** ครอบคลุม P0 (2), P1 (7), P2 (12), P3 (10) ได้รับคำตัดสินจากผู้ใช้ครบถ้วน 100%
  - **F-001 (P0):** `INTERNAL_API_SECRET` fallback 'dev-secret-do-not-use-in-prod' ปล่อยไว้ (ยังไม่แก้)
  - **F-002 (P0 → P2):** FastAPI ผูก `0.0.0.0` ไว้ตามเดิมเพื่อรองรับ LAN และปรับปรุงกฎข้อ 7 ใน `AGENTS.md` ให้สอดคล้อง
  - **ลบโค้ดตายและ endpoint ที่เลิกใช้:** FastAPI 3 endpoints (`/api/v1/health`, `/api/v1/status`, `/api/v1/taxonomy/recheck`), Edge Functions 2 ตัว (`batch-classify`, `storage-processor`), script ตัวอย่าง dead samples 2 ไฟล์
  - **แก้ไข API Routes และ Silent Failures:** ป้องกัน Silent 200/204 บน Edge Cases ใน `recheck`, `resolve`, `history` และย้าย query ของ `StorageImport.tsx` เข้า Route Handler ฝั่งเซิร์ฟเวอร์
  - **ทำความสะอาด `DatabaseService`:** ลบ method เขียนทั้งหมด (20 methods) และ read ที่ไม่ได้ใช้ (7 methods) คงเหลือเฉพาะ method ที่ UI เรียกอ่านจริงที่มี RLS เปิด

### 2) ข้อตกลงสถาปัตยกรรม Type กลาง: Two-Pillar Single Source of Truth ([ADR 0004](adr/0004-two-pillar-single-source-of-truth-types.md))
- **เสาที่ 1 (Database Schema):** PostgreSQL DB (`127.0.0.1:54325`) เป็นแหล่งความจริงเดียว → สร้าง `types/database.types.ts` อัตโนมัติผ่าน `supabase gen types typescript`
- **เสาที่ 2 (AI Service Contracts):** Pydantic Models ใน FastAPI (`127.0.0.1:8000`) เป็นแหล่งความจริงเดียว → สร้าง `types/fastapi.types.ts` อัตโนมัติผ่าน `openapi-typescript`
- **กำจัด Type ซ้ำซ้อน:** เลิกนิยาม Type อิสระกระจัดกระจาย 11 จุดใน 25 ไฟล์ นำมารวมศูนย์ใต้โฟลเดอร์ `taxonomy-app/types/`
- **สคริปต์กลาง:** เพิ่ม `npm run gen:types` ใน `taxonomy-app/package.json` สำหรับรัน on-demand เมื่อ schema หรือ Pydantic เปลี่ยนแปลง

### 3) วางแผนและจัดทำตั๋วงานแก้ไข (Implementation Work Packages)
- จัดกลุ่มข้อค้นพบ 30 ข้อ (ไม่รวม F-001) ออกเป็น 8 ตั๋วงานแบบ Vertical Slice ใน [`.scratch/api-fix-implementation/`](../.scratch/api-fix-implementation/map.md):
  1. `01-pkg1-type-ssot-infrastructure.md` (SSOT Type Setup & Generation Scripts) — บล็อกโดย: ไม่มี
  2. `02-pkg2-fastapi-dead-code-error-handling.md` (ลบ dead endpoints, sanitize error tracebacks, แก้ Pydantic models) — บล็อกโดย: ไม่มี
  3. `03-pkg3-edge-functions-sample-cleanup.md` (ลบ dead Edge Functions & sample scripts) — บล็อกโดย: ไม่มี
  4. `04-pkg4-databaseservice-dead-code-removal.md` (ลบ 20 write methods & 7 dead read methods) — บล็อกโดย: 01
  5. `05-pkg5-nextjs-routes-boundary-fixes.md` (แก้ silent failures, เพิ่ม route history, แก้ payload boundaries) — บล็อกโดย: 01, 04
  6. `06-pkg6-storage-bucket-setup.md` (เพิ่ม migration สำหรับ uploads storage bucket) — บล็อกโดย: ไม่มี
  7. `07-pkg7-automated-tests-active-routes.md` (เพิ่ม integration tests สำหรับ active endpoints) — บล็อกโดย: 02, 05
  8. `08-pkg8-documentation-rewrite.md` (ปรับปรุงเอกสาร API และลบ phantom claims ทั้งหมด) — บล็อกโดย: 02, 03, 05

### 4) ดำเนินการแก้ไข ชำระล้าง และทดสอบเสร็จสมบูรณ์ 100% (Implementation, Verification & Push)
- **ดำเนินงานครบทั้ง 8 Work Packages (ปิด 29/30 ข้อค้นพบ):**
  - **PKG-1 (Type SSOT - ADR 0004):** สร้าง `taxonomy-app/scripts/gen-types.js`, generate `database.types.ts` จาก Postgres (พอร์ต 54325) และ `fastapi.types.ts` จาก OpenAPI (พอร์ต 8000), รวมศูนย์ types ใน `taxonomy-app/types/index.ts`, refactor 25 ไฟล์ใน frontend ให้ import type จาก `@/types`
  - **PKG-2 (FastAPI Cleanup & Sanitization):** ลบ 6 dead endpoints และ router เก่า (`jobs.py`, `match.py`, `background_jobs.py`), ลบ WebSocket `/ws` และ `custom_websockets.py`, sanitize 500 error tracebacks ทุก router ด้วย `logger.exception()` และส่ง generic detail ป้องกันข้อมูลหลุด, ปรับ Pydantic models ใน `models.py` เป็น `snake_case` พร้อม backward-compatible getters/setters
  - **PKG-3 (Edge Functions & Samples Purge):** ลบโฟลเดอร์ `taxonomy-app/supabase/functions/` ทั้งหมด, ปิด `edge_runtime` ใน `config.toml`, ลบ sample scripts ที่เลิกใช้ (`api.ts`, `test_functions.js`, `scripts/test-api.js`), แก้ไข `README_DATASET.md`
  - **PKG-4 (DatabaseService Dead Methods):** ลบ 20 write methods ที่ใช้ anon key แล้วติด RLS และ 7 dead read methods ที่ไม่มีผู้เรียก ใน `taxonomy-app/utils/supabase.ts`
  - **PKG-5 (Next.js Routes Hardening):** ลบ 4 dead routes (`products`, `similarity/[id]`, dead GET ใน taxonomy/synonyms), เพิ่ม `'/api/recheck'` ใน `GATED_READ_PATHS`, เพิ่ม Zod validation ใน active routes, ปรับ `resolve` ตรวจแถวอัปเดตจริง คืน 404 เมื่อไม่พบ ID แทนการตอบ false success, ย้าย `StorageImport.tsx` ไปเรียก `/api/import/history`
  - **PKG-6 (Storage Bucket):** สร้าง migration `20261011000000_create_uploads_storage_bucket.sql` สร้าง bucket `uploads` และ RLS policies สำหรับ anon และ service role
  - **PKG-7 (Automated Integration Tests):** อัปเดต `test_api_client.py` และ `test_taxonomy_import.py` ใน pytest ให้ครอบคลุม active routes (`/scan-internal`, `/import-dedup`), เพิ่ม Jest integration tests สำหรับ `/api/similarity/resolve` (5 tests) และ `/api/keyword-rules/[id]` (3 tests)
  - **PKG-8 (Documentation Alignment):** อัปเดตกฎเหล็กข้อ 7 ใน `AGENTS.md` อนุญาต LAN binding (`0.0.0.0`), rewrite `docs/api/API_ARCHITECTURE.md` และ `api-reference.md` เป็น SSOT, ย้ายเอกสารเก่าเข้า `docs/archive_docs/`, ปรับปรุง README ของ `taxonomy-app` สู่ 14 routes (19 handlers) ที่มีอยู่จริง
- **ผลการทดสอบทั้งหมด (Verification Passed):**
  - **Pytest:** `201 passed, 7 skipped, 0 failed` (100% green ครบทุกชุด)
  - **Jest:** `294 passed, 0 failed` (คงเหลือเพียง 4 suite-level throws เดิมใน `__tests__/integration/*` ที่ต้องต่อ DB ตรง)
  - **TypeScript:** `2 errors baseline เดิม` (0 new errors)
  - **Circular Dependencies (Socraticode):** `No circular dependencies found`
- **Git Commit & Push:**
  - Commit [`c46dcc9f`](https://github.com/kpayakv2/check-products/commit/c46dcc9f83ef4c5b90a330268900962d4c179ba5): `feat: implement two-pillar type SSOT, purge dead API code, and align docs` (105 files changed, 6557 insertions, 3063 deletions)
  - Push สู่ `origin/main` เรียบร้อย (Everything up-to-date)

---

## ✅ Session 12 ต.ค. 2569 — ปิดตั๋ว 03: แก้ปัญหาคู่สินค้าและแถวซ้อน (Unordered Product Pairs)

- **ปิดตั๋ว 03 สำเร็จครบทั้ง 6 ขั้นตอนตาม [ADR 0003](adr/0003-unordered-product-pairs.md) และกติกาใหม่ (Rule 5 TDD, Rule 8 Type SSOT, Rule 9 API Contract):**
  1. **Type SSOT & Resolve Route:**
     - เพิ่ม `SimilarityResolveInput` ใน `taxonomy-app/types/index.ts`
     - ขยาย Jest tests ใน `taxonomy-app/__tests__/api/similarity-resolve.test.ts` (9 passed) ทดสอบ Symmetric search, ไม่เขียนทับ algorithm/match_type/คะแนนเดิม, บันทึก `metadata.history` เมื่อตัดสินซ้ำ, และรับ `ml_prediction` + `confidence` จากหน้าจอ
     - ปรับปรุง `taxonomy-app/app/api/similarity/resolve/route.ts` ตามสเปก พร้อม Zod validation
     - ปรับปรุง `taxonomy-app/components/data-quality/DeduplicationTab.tsx` ให้ส่งคำทำนาย ML และความมั่นใจ ณ ตอนตัดสิน
  2. **เคลียร์ 31 คู่ซ้อนเดิม:**
     - เขียน `scripts/resolve_duplicate_pairs.py` (พร้อม unit test `tests/unit/test_resolve_duplicate_pairs.py` ผ่าน 3/3)
     - ย้ายคำตัดสินของคนจากแถว `cosine` ลงในแถวสแกน `legacy_embedding_scan`, บันทึก `live_similarity_score`, ลบแถว cosine ซ้อน และสำรองข้อมูลไว้ที่ `.scratch/consolidated_pairs_backup.json` (ย้อนได้ด้วย `--revert`)
     - ผลการรัน `--apply`: แถวใน `similarity_matches` ลดจาก 1,909 เหลือ 1,878 แถว, SQL ตรวจสอบคู่ซ้อน `LEAST/GREATEST ... HAVING count(*) > 1` ได้ **0 คู่**
  3. **Migration Unique Index:**
     - สร้างและ apply migration `20261012000000_add_unordered_unique_similarity_matches.sql` สร้าง `UNIQUE INDEX idx_similarity_matches_unordered_pair ON similarity_matches (LEAST(product_a_id, product_b_id), GREATEST(product_a_id, product_b_id))`
     - รัน `npm run gen:types` ซิงก์ Type ทั้งสองเสาหลัก ผ่านการตรวจสอบ mechanical rule tests 9/9
  4. **ปรับปรุงสคริปต์ข้างเคียง:**
     - `scripts/build_similarity_training_data.py`: ปรับเป็นเพิ่มอย่างเดียว (ไม่ลบคำตัดสินของคน 391 แถวอีกต่อไป), ข้ามคู่ที่มีอยู่แล้วแบบสมมาตร, เรียง ID เสม่ำเสมอ (พร้อม unit test `tests/unit/test_build_similarity_training_data.py` ผ่าน 2/2)
     - `scripts/undo_wrong_merge.py`: เปลี่ยนมากรองด้วย `metadata->>resolved_action='merge'`
  5. **เอกสารและการตรวจสอบ (Rule 9):**
     - อัปเดต `docs/api/api-reference.md` บันทึกรายละเอียด payload และพฤติกรรมของ `POST /api/similarity/resolve`
     - Pytest: 206 passed, 7 skipped
     - Jest: 307 passed, 0 failed
     - TypeScript: 2 baseline errors เดิมใน `synonym.integration.test.ts` (0 new errors)

---

## ✅ Session 10-11 ต.ค. 2569 — จับคู่สินค้าซ้ำ + ปิดงาน accessibility

### 1) การสแกนหาสินค้าซ้ำในสตอกจับผิดเป็นส่วนใหญ่ (แก้แล้ว บางส่วน)
- **ที่พบ:** `auto_duplicate` 644 คู่ที่ระบบว่า "สินค้าเดียวกัน" มี **412 คู่ (64%) ที่ตัวเลขในชื่อไม่ตรงกัน** — คู่ที่ embedding ให้ 0.993-0.998 เป็นคนละ SKU ทุกคู่ (`หม้อหู - จระเข้ #22` ↔ `#28`, `ถ่านAA` ↔ `ถ่านAAA`) เพราะ embedding มอง `100g` กับ `150g` เกือบเหมือนกัน แต่ในร้านนี้ตัวเลขคือตัวแยก SKU
- **ปลดป้ายปลอม:** 1,344 แถวที่เครื่องประทับ `reviewed=true` ให้ตัวเองถูกปลดแล้ว (`scripts/unmark_machine_reviewed_matches.py`, ย้อนได้ด้วย `--revert`) แถว `reviewed=true` จาก 1,396 → 140 ในนั้น**คนตรวจจริง 103** (88 ที่ตัดสินใน session นี้ + 15 ที่คนกดปุ่ม merge/keep_both ในหน้า Verify) และ **37 คือ `import_duplicate` ที่เครื่องตัดสินด้วย threshold ตอน import** (`metadata.labelled_by='threshold_import'` แต่ `import/commit/route.ts` ประทับ `reviewed:true` ให้ — บั๊กชนิดเดียวกับการสแกน — **แก้แล้วทั้งสามต้นตอ** (route นำเข้า · ตัวสร้างข้อมูลฝึก · การสแกน) ข้อมูล 37 แถวปลดป้ายแล้ว (`scripts/unmark_machine_import_matches.py`) ตอนนี้ `reviewed=true` เหลือ 103 แถว = คนตัดสินจริงทั้งหมด (88 + 15) · `tests/unit/test_reviewed_means_human.py` บังคับว่าเขียน `reviewed=true` ได้เฉพาะเส้นทางที่คนกด) · **`reviewed` สงวนให้คนเท่านั้น** (ดู CONTEXT.md)
- **กฎอ่านตัวเลข:** `src/core/product_identity.classify_pair` พูดได้สองอย่าง คือ "คนละสินค้า" (เลขไม่ตรง) กับ "สินค้าซ้ำ" (ชื่อเหมือนเป๊ะหลังตัดเครื่องหมาย) นอกนั้นเงียบ · เหตุผลและทางเลือกที่ปฏิเสธ: `docs/adr/0002-numeric-veto-before-ml-matching.md`
- **วัดกับคนตัดสินเอง 88 คู่** (ซ่อนคำตอบกฎและคะแนนไว้ สลับลำดับ): กิ่งเลขไม่ตรง 25/25 (คู่ที่ embedding มั่นใจสูงสุด) · กิ่งชื่อเหมือนเป๊ะ 48/48 (ครบทั้งกลุ่ม) · กิ่งเลขฝั่งเดียว **12/15 = 80% ไม่ผ่านเกณฑ์ 95% จึงถอดออก** · ชุดวัดผลแช่แข็ง: `tests/fixtures/dedup_human_labels_v1.json` (เก็บแค่ข้อสอบกับเฉลยของคน คำตอบของกฎรันสดทุกครั้ง)
- **ต่อกฎเข้าต้นทางแล้ว:** `is_pair_resolved()` ใน `internal_match.py` เรียกจาก 3 จุดในลูปสแกน — การสแกนครั้งต่อไปไม่ยื่นคู่เลขไม่ตรงให้คนดู
- **เพดานของการจับคู่ด้วยชื่อ:** `กล่องฝาปิด - สีใส 555 SMT` = `กล่องตะเกียบฝาใส` (ผู้ใช้ยืนยัน) ชื่อแทบไม่มีคำตรงกัน embedding ให้ 0.745 — **โมเดลที่เก่งกว่า (Jev/OpenThai) ก็อ่านใจไม่ได้** ทางออกคือบาร์โค้ด/รหัสซัพพลายเออร์/คน
- **สถานะ DB:** ผู้ใช้รันสคริปต์ลงแล้ว — คนตรวจจริง 88 คู่ลง `reviewed=true` แล้ว (ซ้ำ 51 · คนละสินค้า 37) · คำตัดสินของกฎ 1,239 แถวอยู่ใน `match_type='rule_numeric_mismatch'` (ไม่แตะ `reviewed`)
- **เส้นทาง import ใช้กฎแล้ว (11 ต.ค.):** `/import-dedup` ติด `identityVerdict` ให้ทุกคู่ (`annotate_identity`) และ `classifyDedupBucket` ใช้ตัดสิน — ทิ้ง ("มีในสตอกแล้ว") ได้ต่อเมื่อคะแนน ≥0.95 **และ**กฎยืนยันว่าซ้ำ · กฎว่าคนละสินค้า → "ของใหม่" ทุกช่วงคะแนน · นอกนั้นส่งให้คน (วัดบนไฟล์ทดสอบ 405 รายการ: ทิ้งผิด 3 จาก 37, ก้ำกึ่งที่ไม่ควรให้คนดู 77 จาก 147) · `/file-dedup` ไม่แก้ เพราะผู้เรียกเดียวคือ Edge Function ที่ไม่มี Edge Runtime รันอยู่ในเครื่องเลย
- **ข้อมูลไฟล์ทดสอบ 405 รายการแก้แล้ว:** ย้ายสินค้า 80 รายการที่กฎว่าคนละสินค้าไป "ของใหม่" (`scripts/reroute_import_batch_by_rule.py`, ย้อนได้ด้วย `--revert`): 3 รายการที่ถูกทิ้งผิดกลับมา (`เก้าอี้เตี้ย 366` · `กะละมัง 004 58` · `กล่องแช่4401`) + 77 ออกจากคิวก้ำกึ่ง → ของใหม่ 301 · ก้ำกึ่ง 70 · มีในสตอกแล้ว 34 · คืน `ขันน้ำลายไทย 8 CM สีเงิน` เป็น `approved` (เคยถูกกด merge ผิดในหน้า Verify) ด้วย `scripts/undo_wrong_merge.py`
- **รอบสอง — คนตัดสิน 481 รายการ (11 ต.ค.):** สินค้านำเข้าก้ำกึ่ง 70 รายการ **เป็นของที่มีในสตอกแล้วจริง 66 (94%)** · คู่ในสตอกที่กฎเงียบ 411 คู่: ตัวเดียวกัน 87 · คนละตัว 303 · ไม่แน่ใจ 21 · **ต่ำกว่า 0.90 ไม่มีของซ้ำเลย (0 จาก 115)**, 0.90–0.95 ซ้ำ 8%, ≥0.95 ซ้ำ 41% · ชุดวัดผลแช่แข็ง `tests/fixtures/dedup_human_labels_v2.json` ลง DB ด้วย `scripts/apply_human_dedup_labels_r2.py` แล้ว: ไฟล์ 405 รายการเหลือ ของใหม่ 303 · มีในสตอกแล้ว 100 · ก้ำกึ่ง 2 · `reviewed=true` 474 แถว (103 + 68 + 303) ทุกแถวมีคนตัดสิน
- **ผู้ใช้รวมสินค้าในหน้าตรวจซ้ำแล้ว 89 คู่ (11 ต.ค.)** (merge 76 · keep_both 13) — แต่หน้านั้นแสดงแต่ชื่อ: **35 จาก 76 การรวมบาร์โค้ดต่างกัน** (22 คู่ต่างทั้งราคา) ยังไม่คืน · จำนวน 89 มาจาก เกณฑ์ 90% + เพดาน limit 100 + ตัวกรอง ML ที่ซ่อนคู่ (ตอนนี้สแกน 90% เจอ 250 คู่ ML ซ่อน 225) · resolve route สร้างแถวซ้อน 31 คู่ (ทิศคู่สลับ) · ตั๋วอยู่ที่ `.scratch/dedup-evidence-and-ml-filter/`
- **ยังค้าง:** (ก) ตั๋ว 01-03 ใน `.scratch/dedup-evidence-and-ml-filter/` (หลักฐานราคา/บาร์โค้ด · ตัวกรอง ML ซ่อนของซ้ำ · แถวซ้อน) · (ข) ตอบ "ไม่แน่ใจ" 21 คู่ + 2 สินค้านำเข้า (อ่านจากราคา/บาร์โค้ดแล้ว: 18 น่าจะคนละตัว · 4 น่าจะตัวเดียวกัน · ตะกร้าวงรีตัดสินไม่ได้ — ยังไม่ได้ลง DB) · (ค) ข้อเสนอ: ยกเกณฑ์คะแนนการสแกนเป็น 0.90 (ผู้ใช้ใช้ 90% แล้ว)
- **ตั๋ว 03 (แถวซ้อน) — ตกลงแบบกับผู้ใช้ครบแล้ว ยังไม่ลงมือ (11 ต.ค. บ่าย):** สาเหตุจริงไม่ใช่ "หน้าจอส่งทิศสลับ" — route เรียงไอดีอยู่แล้ว แต่แถวเก่าที่ `build_similarity_training_data.py` เขียนไม่ได้เรียง (~940 แถว) · ทั้ง 31 คู่ = แถว `cosine` ที่คนตัดสิน + แถว `legacy_embedding_scan` ค้าง · ⚠️ **ห้ามรัน `build_similarity_training_data.py` จนกว่าจะแก้** — มันลบทุกแถวของ algorithm นั้น รวมคำตัดสินของคน 391 แถว · คำตัดสิน 9 ข้อ + ลำดับลงมือ อยู่ท้ายไฟล์ตั๋ว 03 · คำศัพท์ใหม่ **คู่สินค้า**/**คำเดาของเครื่อง** ใน `CONTEXT.md` · [ADR 0003](adr/0003-unordered-product-pairs.md)

### 2) ปิดงาน WCAG 2.2 AA ส่วนที่ค้าง
- แก้ตัวอักษร <12px **13 จุด** (รวม `text-[9px]` ของ keycap และ `error.tsx` 4 ไฟล์ที่ contrast ตกด้วย) · `animate-pulse` ที่ไม่มี `motion-safe:` 6 จุด · ข้อความอธิบายขั้นตอนใน `DeduplicationTab` ที่โผล่เฉพาะตอน hover (ตอนนี้แสดงตลอด) · หน้า `/products` ตอนโหลดเลื่อนแนวนอนได้ที่ 375px (วงกลมเบลอ `w-96` ไม่ถูกตัด → เพิ่ม `overflow-hidden`)
- **ที่ไม่ทำโดยตั้งใจ (แผนเขียนผิด):** `role="tab"` ให้ wizard — เป็น stepper (`<nav><ol>` + `aria-current="step"`) ที่ถูกรูปแบบ WAI-ARIA อยู่แล้ว ใส่ tab จะทำให้ผิด · `ColumnMappingStep` ไม่มีปุ่มซ่อนใต้ hover เลย · reduced-motion ส่วนใหญ่ครอบคลุมแล้วด้วย `motion-safe:` เหลือแค่ 6 จุดที่แก้ใน session นี้
- **ตรวจ:** `__tests__/accessibility/conventions.test.ts` (guard จากซอร์ส 3 ข้อ) + `e2e/accessibility.spec.ts` (28 เทสต์ อ่านอย่างเดียว: scroll 375px, ขนาดตัวอักษรจริง, กด Tab ไล่ทั้ง 7 หน้า รวมทุกแท็บ, reduced-motion) · jest **281 passed** (+4 suite เดิมที่ล้มเพราะ `.env.local`) · tsc เหลือ 2 error เดิม · Playwright **28/28**
- **ยังไม่ได้ทำ:** การไล่คีย์บอร์ด/โปรแกรมอ่านหน้าจอโดยคนจริง — spec กด Tab ตรวจได้แค่ว่าโฟกัสไปถึงและมองเห็น ไม่ใช่ว่าลำดับสมเหตุสมผล · นอกขอบเขตตามแผน: `app/ai-brain`, metadata รายหน้า, เปลี่ยนคำอังกฤษเป็นไทย

---

## ✅ Session 20 ก.ย. 2569 — WCAG 2.2 Level AA Accessibility Remediation

ปรับปรุงการเข้าถึงตามมาตรฐาน WCAG 2.2 ระดับ AA ครบทั้ง 7 หน้าที่อยู่ในขอบเขตการตรวจสอบ (`app/page.tsx`, `app/products/page.tsx`, `app/unlock/page.tsx`, `app/data-quality/page.tsx`, `app/taxonomy/page.tsx`, `app/settings/page.tsx`, `app/import/page.tsx`) โดยไม่แตะ `PosExportTab.tsx` และคง `data-testid` เดิมทุกจุด

### 🛠️ สิ่งที่ทำในแต่ละขั้นตอน
1. **Modal Component & Focus Ring (`components/ui/Modal.tsx`)**:
   - สร้างคอมโพเนนต์ `<Modal>` กลางพร้อมระบบ Focus Trap (Tab/Shift+Tab), ปิดด้วยปุ่ม `Esc`, คืน Focus ไปยังปุ่มที่เปิดเมื่อปิด, และประกาศ `role="dialog" aria-modal="true"`
   - ส่งออกค่า `FOCUS_RING` รวม (`focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2`) เพื่อให้ทุกปุ่มและ input มีสถานะ Focus ที่ชัดเจนและเป็นเอกภาพ
2. **Dashboard & Layout (`Sidebar.tsx`, `Header.tsx`, `app/page.tsx`)**:
   - แก้ไข Contrast ข้อความและไอคอนให้ผ่านเกณฑ์ 4.5:1 (เช่น `text-slate-600`/`text-slate-700` แทน `text-slate-400`, `text-indigo-900` บนพื้นหลังอ่อน)
   - ปรับเมนูและสถานะระบบให้มี `role="status"` และ `aria-live="polite"`
3. **Stock Browser (`app/products/page.tsx`)**:
   - ผูก `<label htmlFor>` กับช่องค้นหาและตัวกรองทุกตัว, เพิ่ม `<caption>` และ `scope="col"` บนตารางสินค้า
   - ปรับสีแท็กสถานะ `approved`/`rejected`/`pending_*` ให้มี Contrast ≥ 4.5:1 และขนาดตัวอักษร ≥ 12px
4. **Unlock (`app/unlock/page.tsx`)**:
   - เพิ่ม `<label htmlFor="unlock-secret">`, `autoComplete="current-password"`, `role="alert"` สำหรับข้อความแจ้งเตือนรหัสผ่านผิด
5. **Data Quality Center (`app/data-quality/page.tsx`, `DeduplicationTab.tsx`, `VerifyTab.tsx`, `AutoLearnTab.tsx`)**:
   - ปรับแท็บหลักให้เป็น ARIA tablist/tab รองรับการเลื่อนด้วยปุ่มลูกศร (ArrowLeft/ArrowRight, Home, End)
   - ปรับการ์ดสรุปและตัวกรอง, ปรับสี Badge และตัวเลือกให้ได้ Contrast AA
   - *คง `PosExportTab.tsx` ไว้ตามเดิม 100% ตามข้อตกลง*
6. **Taxonomy Manager (`app/taxonomy/page.tsx`, `SynonymsPanel.tsx`)**:
   - ปรับแท็บสลับ Tree / Synonyms ให้เป็น ARIA tabs
   - แปลง Modal สร้าง/แก้ไขหมวดหมู่และ Synonym มาใช้ `<Modal>` พร้อมฟอร์มที่เชื่อมโยง `id`/`htmlFor`
   - ทำให้ปุ่ม Action (Edit/Delete) ในแต่ละ Node มองเห็นได้เมื่อรับคีย์บอร์ดโฟกัส (`group-focus-within:opacity-100`)
7. **Settings (`app/settings/page.tsx`)**:
   - ปรับแท็บการตั้งค่าให้รองรับคีย์บอร์ด, ฟอร์มเชื่อมโยง `<label>`, กล่องทดสอบ Keyword/Regex เพิ่ม `aria-live="polite"`, ปรับปุ่มแก้ไข/ลบกฎให้มองเห็นเมื่อ Focus
8. **Import Wizard (`app/import/page.tsx`, `components/Import/*`)**:
   - ตัวระบุขั้นตอน Wizard ใช้ `aria-current="step"` และมี Focus Ring
   - Progress bar มี `role="progressbar"` พร้อม `aria-valuenow`, `aria-valuemin`, `aria-valuemax`
   - ตารางเปรียบเทียบและประวัติการนำเข้ามี `<caption>` ที่ซ่อนด้วย `sr-only` และ `scope="col"`
   - แถวประวัติการนำเข้าและรายการ Storage เป็น Interactive element ที่กดปุ่ม Enter หรือ Space เพื่อขยายดูรายละเอียดได้

### 🧪 ผลการทดสอบ
- `npx tsc --noEmit`: มีเพียง 2 error เดิมใน `__tests__/integration/synonym.integration.test.ts` (0 new errors)
- `npx jest --ci`: 35 passed, 4 suite-level live-DB throws ตามเอกสาร `AGENTS.md`, **278 passed / 278 tests (100% ผ่านทั้งหมด)**

---

## ✅ Session 30 ส.ค. 2569 — กู้ชุด Playwright ที่ผุ (ขั้น 1-3)

ชุด e2e เดิมไม่ใช่ด่านกันของเสีย มันเป็นด่านหลอก — วัดจริงแล้วเป็นแบบนี้

**สิ่งที่ลบ (3 ไฟล์ 744 บรรทัด)**
- `antigravity-specialist.spec.ts` — **ไม่มี `expect()` สักบรรทัด** เก็บ failure ใส่ array แล้ว `console.log` ทิ้ง ผ่านเสมอไม่ว่าหน้าจอจะพังแค่ไหน และเป็นต้นเหตุ 6 ใน 9 tsc error
- `real-user-workflows.spec.ts` — collect ไม่ผ่าน เพราะ import `__tests__/setup/database-setup.ts` ที่ throw เมื่อไม่มี env / อ้าง testid 54 ตัว มีจริง 6
- `product-review.spec.ts` — 13 เทสต์กด approve/reject บน `/products` ที่กลายเป็นหน้าอ่านอย่างเดียวไปแล้ว / testid 20 ตัว มีจริง 2

ผลทันที: **`tsc --noEmit` จาก 9 error เหลือ 2** (ที่เหลืออยู่ใน `__tests__/integration/synonym.integration.test.ts` ไม่เกี่ยวกับ e2e)

**สิ่งที่แก้ในคอนฟิก**
- ตัด 5 browser projects เหลือ chromium ตัวเดียว และตั้ง `workers: 1` + `fullyParallel: false`
  — ไม่ใช่เรื่องความเร็ว แต่เพราะรันขนานแล้ว **พังจริง 6/6** สองสาเหตุ: ทุกเทสต์ใช้ DB จริงตัวเดียวกัน และ dev server คอมไพล์หน้าเว็บตอนถูกเรียกครั้งแรก ปุ่มถูกวาดออกมาก่อนที่ React จะผูก `onClick` คลิกที่ลงไปก่อนหน้านั้นหายเงียบไม่มี error ให้จับ
- เพิ่ม `playwright.setup.ts` (globalSetup) ปลดล็อกเซสชันครั้งเดียวก่อนทั้งชุด แล้วเก็บคุกกี้ไว้ที่ `e2e/.auth/state.json`
  — ถ้าไม่มีตัวนี้ `middleware.ts` จะตอบ 401 ให้ทุกคำขอที่ไม่ใช่ GET ทุกเทสต์ที่กดบันทึกจะล้มโดยไม่เกี่ยวกับ UI เลย
  — **ต้องวางไว้นอก `testDir`** ถ้าวางใน `e2e/` Playwright จะฟ้อง "test.describe() called in a file imported by the configuration file"
  — `e2e/.auth/` เข้า `.gitignore` แล้ว เพราะ token คือ sha256 ของ `INTERNAL_API_SECRET`

**`synonym-management.spec.ts` เขียนใหม่ — ผ่าน 6/6 สามรอบติด**
- หน้า `/synonyms` ถูกยุบเป็นแท็บใน `/taxonomy` ไปแล้ว สเปกเดิมจึงตกตั้งแต่ `beforeEach`
- เพิ่ม `data-testid="tab-tree"` / `tab-synonyms` ใน `app/taxonomy/page.tsx` เพื่อไม่ต้องเกาะข้อความไทยบนปุ่ม
- เดิมเทสต์ **แก้ชื่อและลบ synonym แถวแรกที่บังเอิญเจอ** = ทำลายข้อมูลจริงทุกรอบที่รัน ตอนนี้ทุกเทสต์สร้างข้อมูลของตัวเองแล้วเก็บกวาดใน `finally`
- ยืนยันด้วยการนับแถวก่อน-หลัง: `synonym_lemmas` 28 / `synonym_terms` 97 เท่าเดิมเป๊ะหลังรัน 3 รอบ

**บั๊กจริงที่เจอระหว่างทาง (ยังไม่แก้)**
`POST /api/synonyms` ตอบ 400 ถ้า `terms` ว่าง แต่ฟอร์มใน `SynonymsPanel.tsx` ไม่ได้บังคับข้อนี้ — ผู้ใช้กดบันทึกได้ แล้วได้แค่ toast แดงลอย ๆ ไม่บอกว่าต้องใส่คำพ้องอย่างน้อย 1 คำ

**ตัวเลขที่วัดได้จริงหลังจบขั้น 1-3 (รันเต็มชุด 18.7 นาที)**
| ไฟล์ | ผล |
|---|---|
| `synonym-management.spec.ts` | ✅ 6/6 |
| `recheck-legacy.spec.ts` | ✅ 3/3 (ต้นแบบของชุดนี้ testid ตรงกับแอปครบ) |
| `taxonomy-management.spec.ts` | ❌ 0/11 — testid ตรงแค่ 2 จาก 14 |
| `import-workflow.spec.ts` | ❌ 0/2 — ยิงไป `/import/wizard` ที่ไม่มีแล้ว |
| `import-validation.spec.ts` | ❌ 0/1 — เหมือนกัน |
| `import-single-column.spec.ts` | ❌ 0/1 — เหมือนกัน |
| **รวม** | **9 ผ่าน / 15 ตก จาก 24** |

เทียบของเดิม: 46 เทสต์ใน 9 ไฟล์ × 5 browser = 230 การรัน โดยที่ไฟล์ที่ "ผ่าน" ตัวหนึ่งไม่ได้ตรวจอะไรเลย

**ยังเหลือ (ขั้น 4-6)**
- [ ] เขียน `taxonomy-management.spec.ts` ใหม่ให้ตรงกับ `TaxonomyTree` ตัวจริง (หรือลบทิ้งถ้าไม่คุ้ม)
- [ ] ยุบ 3 ไฟล์ import ให้เหลือไฟล์เดียวที่ยิงไป `/import` แล้วเดินผ่าน wizard 5 ขั้นจริง
- [ ] เพิ่มสเปกคลุม `/data-quality → Verify` (`keep-btn` `discard-btn` `tab-verify-category` `category-select` `confirm-category-btn` `delete-rule`) — เส้นทางที่พังเงียบนานที่สุดและเพิ่งซ่อมเสร็จ ยังไม่มีตาข่ายรับเลย

### 🔓 ตรวจเรื่องระบบล็อกอิน — ไม่มี และไม่เคยมี

ตรวจ 4 ทาง: `supabase.auth.*` ไม่ถูกเรียกเลยสักจุดใน `app/` `components/` `utils/` · ไม่มีหน้า login/signin มีแต่ `/unlock` · `auth.users` มี **0 แถว** · ไฟล์ที่แตะคุกกี้มี 3 ไฟล์เท่านั้น (`middleware.ts`, `api/unlock/route.ts`, `utils/internal-auth.ts`)

`/unlock` คือ **รหัสผ่านตัวเดียวที่ทั้งออฟฟิศใช้ร่วมกัน** ไม่ใช่การล็อกอิน — token คือ `sha256(INTERNAL_API_SECRET)` ตรง ๆ จึงเป็นค่าเดียวกันทุกคนทุกเบราว์เซอร์ตลอดไป, `maxAge` 30 วันเป็นข้อตกลงฝั่งเบราว์เซอร์เท่านั้น (เซิร์ฟเวอร์ไม่ได้จำว่าออกใบไหนไป คุกกี้ที่ก๊อปไปใช้ได้ไม่มีวันหมดอายุ), เพิกถอนทีละคนไม่ได้ และไม่มี flag `secure` เพราะรันบน HTTP ธรรมดาใน LAN

**ผลต่อ RLS: 42 จาก 56 policy ไม่มีทางเป็นจริงได้เลย** (นับจาก `pg_policies`)

| เงื่อนไขที่ policy ขอ | จำนวน | เป็นจริงได้ไหม |
|---|---|---|
| `auth.role()` เป็น `taxonomy_editor`/`taxonomy_admin` — INSERT/UPDATE/DELETE อย่างละ 12 | 36 | **ไม่** Supabase ออกให้แค่ `anon`/`authenticated` |
| เงื่อนไขเดียวกันบน SELECT (`audit_logs`, `imports`, `product_attributes`, `system_settings`) | 4 | **ไม่** — สี่ตารางนี้อ่านด้วย anon key แล้วได้ค่าว่าง |
| `auth.uid() = reviewer_id` | 2 | **ไม่** — ไม่มี user id ให้จับคู่ |
| `false` ตรง ๆ (`ml_training_history` INSERT/DELETE) | 2 | ไม่ โดยตั้งใจ |
| SELECT ที่เปิด (`true` หรือ `auth.role() IS NOT NULL` ซึ่ง `anon` ผ่าน) | 11 | ได้ |
| INSERT ที่เปิด (`true`) | 1 | ได้ |

แปลว่า **ด่านกันจริงมีชั้นเดียว คือ `middleware.ts`** ส่วน policy ที่อ้าง `auth.*` เขียนไว้เผื่อระบบล็อกอินที่ไม่เคยมี — อย่านับเป็นชั้นที่สอง และอย่าแก้ปัญหาเขียนข้อมูลไม่ได้ด้วยการเพิ่ม policy เพราะไม่มีอะไรทำให้มันเป็นจริงได้

นี่คือคำอธิบายรากของอาการ silent failure ที่ไล่ปิดมาตลอด 28-30 ส.ค. — anon key `UPDATE` ได้ 200 พร้อม array ว่าง, `DELETE` ได้ 204 ที่ไม่ลบอะไร ไม่มี error ให้จับ หน้าเว็บจึงเดินเข้าทางสำเร็จแล้วขึ้น toast เขียวหลอก

บันทึกไว้ใน `CLAUDE.md` → Authentication พร้อมคอมเมนต์ใน `utils/internal-auth.ts` และ `middleware.ts` แล้ว **ยังไม่ได้แก้พฤติกรรมอะไร** — ถ้าจะทำ Supabase Auth จริงคืองานใหญ่ที่กระทบทุก route ที่ตอนนี้ใช้ service role

**หมายเหตุสำหรับคนรันต่อ:** ถ้า dev server ค้างอยู่ในสภาพเสีย (`.next` โดนทับด้วยผลของ `npm run build`) Playwright จะเกาะเซิร์ฟเวอร์ตัวนั้นเพราะ `reuseExistingServer: !CI` แล้วรายงานว่าทุกอย่างตก ซึ่งไม่ได้บอกอะไรเลย — ปิดเซิร์ฟเวอร์ ลบ `.next` แล้วปล่อยให้ Playwright เปิดเอง

---

## ✅ Session 29 ส.ค. 2569 (รอบสี่) — งานตรวจใน /data-quality บันทึกไม่ลงเลย

ตรวจผลกระทบจากรอบสามแล้วเจอว่ารากเดียวกัน (anon key ชน RLS) ยังเหลืออยู่ในจุดที่หนักที่สุด
คือแท็บ Verify ซึ่งเป็นที่ทำงานของงานค้าง 368 รายการที่รอบสองย้ายมารวมไว้ตรงนี้

**สิ่งที่พัง**
- `VerifyTab` เขียน `products` ตรงด้วย anon key — ยิงจริงได้ `PATCH 200` พร้อม `[]` และ `DELETE 204`
  โดยไม่มีแถวไหนเปลี่ยน ไม่มี error ให้จับ กดตรวจแล้วรีเฟรชก็เจอรายการเดิมค้างที่เดิม
- `human_feedback` ยิ่งไปกว่านั้น: คอลัมน์ที่โค้ดส่งไป (`product_id` / `category_id` / `is_correct` /
  `comment`) **ไม่มีอยู่ในตารางเลย** ต่อให้ใช้ service role ก็ insert ไม่ผ่าน
  ของจริงคือ `old_product` / `new_product` / `similarity_score` / `human_decision` (NOT NULL ทั้งชุด)
  ซึ่งคือ "คู่ที่คนตัดสินว่าซ้ำ/ไม่ซ้ำ" — ตรงกับด่าน 1 พอดี ส่วนการยืนยันหมวดต้องลง `review_history`
- `AutoLearnTab.deleteRule` ลบด้วย anon key แล้วตัดการ์ดออกจากจอทันที ดูเหมือนลบสำเร็จจนกว่าจะรีเฟรช

**สิ่งที่แก้**
- เพิ่ม `POST /api/verify` (keep / discard / confirm_category) และ `DELETE /api/keyword-rules/[id]`
  ทั้งคู่ใช้ service role และตอบ 404 เมื่อไม่มีแถวไหนเปลี่ยนจริง
- ด่าน 1 บันทึก `human_feedback` **ก่อน** ลบของซ้ำ เพราะ `review_history` ผูก FK แบบ CASCADE
  จะหายไปพร้อมสินค้า ส่วน `human_feedback` ไม่มี FK ถึง `products` จึงอยู่ต่อได้
- ด่าน 2 เขียน `review_history` แล้วเรียก `/api/v1/learn/verify` แบบเดียวกับ `/api/recheck`
- หน้าเว็บทั้งสองแท็บอัปเดตตัวเองเฉพาะตอน route ยืนยันว่าเขียนจริง และแสดงข้อความจาก route เมื่อพลาด
- `VerifyTab` เคยโหลดรายการซ้ำสองรอบทุกครั้งที่เข้าหน้า เพราะ `fetchData` มี `taxonomy.length`
  เป็น dependency — แยกการโหลดหมวดหมู่ออกเป็น effect ของตัวเอง

**ยืนยันกับฐานข้อมูลจริง** (คืนค่าข้อมูลทดสอบกลับหมดแล้ว)
- keep → สินค้าเปลี่ยนเป็น `pending_review_category` และเกิดแถวแรกใน `human_feedback` (ตารางนี้เคยว่างมาตลอด)
- confirm_category → `status='approved'` + `reviewed_at` + แถวใน `review_history` + `learned: true`
  (FastAPI สร้างกฎ `auto_learned` ให้จริง)
- ลบกฎนั้นผ่าน route → หายจาก DB จริง · id ที่ไม่มีอยู่ → 404 ทั้งสองเส้น
- เทสต์: jest 186 ผ่าน 0 ตก (เหลือ 4 suite ที่ล้มเพราะไม่มี env เหมือนเดิม) · tsc 9 error ตาม baseline

**เก็บกวาดต่อในรอบเดียวกัน**
- `GET /api/settings` และ `GET /api/import/history` ถูกกั้นด้วย session cookie แล้ว
  (สองเส้นนี้อ่านผ่าน service role ข้าม RLS — ปล่อย GET ไว้เท่ากับเปิดข้อมูลที่ตั้งใจปิดให้ทั้งวง LAN)
  ยืนยันกับเซิร์ฟเวอร์จริง: ไม่มีคุกกี้ → 401 ทั้งคู่ · ปลดล็อกแล้ว → 200 · `/api/products` ยังเปิดตามเดิม
  สองหน้าที่เรียกมันเคยกลืน error แล้วโชว์ "ไม่มีข้อมูล" ตอนนี้บอกให้ไปปลดล็อกที่ /unlock
- ลบ `/api/products/[id]/review` (เขียนด้วย anon key แบบเดียวกัน ไม่มีใครเรียกแล้ว)
  พร้อม `DatabaseService.updateProductStatus` / `createReviewHistory` ที่มีมันเป็นผู้เรียกรายเดียว
  และ `utils/database-service.ts` (302 บรรทัด คลาสชื่อซ้ำที่ไม่เคยมีใคร import)
- `docs/SYSTEM_OVERVIEW_TH.md` เขียนใหม่ตามของจริง — วิซาร์ด 5 ขั้น + `/api/import/commit`
  แทนที่ `ProcessingStep.tsx` → `/api/import/process` ที่ลบไปแล้ว
- เทสต์ `WizardTab` ที่ตกแบบสุ่ม ~1 ใน 3 รอบ เจอต้นเหตุจริงแล้ว: `runToDedup` รอแค่ "ยิงคำขอแล้ว"
  ยังไม่ได้รอให้ผลลัพธ์ลง `saveResult` (โค้ดถูก เทสต์ผิด) — รัน 6 รอบติดผ่านหมด
- ตัวเลขล่าสุด: jest **195 ผ่าน 0 ตก** (4 suite ที่ล้มเพราะไม่มี env เหมือนเดิม) · tsc 9 error ตาม baseline

**ยังเหลือ (รอเจ้าของงานตัดสิน)**
- ชุด Playwright ยังผุอยู่ (ผ่าน 2 จาก 20) ต้องเขียนใหม่ก่อนใช้เป็นด่านตรวจ
- สาขา `fix/status-mismatch-and-page-cleanup` merge เข้า `main` แล้ว (30 ส.ค. 2569) ยังไม่ได้ push ขึ้น origin
- เซิร์ฟเวอร์ dev ที่รันอยู่เสิร์ฟ chunk เก่าค้าง (ผลจาก `npm run build` ทับ `.next` ในรอบก่อน)
  API ใช้งานได้ปกติ แต่หน้าเว็บต้อง restart `npm run dev` ก่อนถึงจะเปิดดูได้

---

## ✅ Session 29 ส.ค. 2569 (รอบสาม) — บั๊กหน้า /taxonomy และ /ai-brain

เจ้าของงานแจ้งว่าสองหน้านี้มีปัญหา ตรวจแล้วเจอของจริง 3 เรื่อง (ไม่ใช่ของใหม่จากรอบสอง)

### 🔴 /taxonomy เขียนอะไรไม่ได้เลย — และ "ลบ" หลอกว่าสำเร็จ
ทุกหน้าคุยกับ Supabase ด้วย **anon key** แต่ policy ของ `taxonomy_nodes` /
`synonym_lemmas` / `synonym_terms` / `system_settings` ให้เขียนได้เฉพาะ
`taxonomy_editor` / `taxonomy_admin` (มาตั้งแต่ migration แรก `20250924120000` ไม่ใช่ของรอบที่แล้ว)
ยิงจริงกับ DB แล้วได้: `INSERT` → **42501**, `UPDATE` → **200 พร้อม array ว่าง**, `DELETE` → **204 ที่ไม่ลบอะไร**
สองอันหลัง**ไม่มี error** หน้าเว็บจึงขึ้น "ลบเรียบร้อยแล้ว" ทั้งที่ข้อมูลยังอยู่ครบ
- [x] `utils/admin-db.ts` (ใหม่) — create/update/delete/upsert ผ่าน `supabaseAdmin`
      คืน `null`/`false` เมื่อไม่มีแถวถูกแตะ แทนที่จะเงียบแล้วดูเหมือนสำเร็จ
- [x] `/api/taxonomy`, `/api/synonyms` (+ `[id]`) เขียนผ่าน service role และตอบ **404** เมื่อไม่มีแถวตรง
- [x] `/api/settings` (ใหม่) — หน้า `/settings` เดิมอ่าน `system_settings` ตรง ๆ ได้ **406 ทุกครั้งที่โหลด**
- [x] อีกบั๊กที่ซ้อนอยู่: ฟอร์มส่ง `parent_id: ''` ไปให้คอลัมน์ uuid → `22P02` สร้างหมวดไม่ได้ตั้งแต่แรก
      แก้ด้วย `z.preprocess` ที่ route + ตัดคีย์ค่าว่างทิ้งใน `admin-db`
- [x] `POST /api/synonyms` บังคับให้ส่ง `terms` มา **แล้วไม่เคยบันทึก terms เลย** — คำพ้องที่พิมพ์หายเงียบ ๆ
- [x] ตัวนับ "Global Nodes" นับเฉพาะโหนดบนสุด (12) → นับทั้งต้น = **134**

### 🔴 /ai-brain โชว์ "ความมั่นใจในการปัดตก 85%" ที่ฝังไว้ในโค้ด
`src/api/routers/learn.py` เขียนว่า `average_confidence = 85.0 # Fixed or from training history`
ทั้งที่ `ml_feedback_learning.py` คำนวณค่าจริงได้อยู่แล้วแต่ไม่มีใครเรียกใช้
- [x] ตอนเทรนเก็บ `average_confidence` (ค่าเฉลี่ยความน่าจะเป็นสูงสุดบนชุดทดสอบ) ลง training history
- [x] `/learn/status` ส่งค่าจริง และส่ง `null` เมื่อโมเดลถูกเทรนไว้ก่อนมีฟิลด์นี้
- [x] หน้าเว็บ**ซ่อนการ์ดไปเลย**เมื่อไม่มีค่า (ไม่โชว์ 0% ไม่เดา) — โมเดลปัจจุบันเข้าเคสนี้จนกว่าจะกด retrain

### ⚠️ เรื่องที่เกิดจากเซสชันนี้เอง
`npm run build` ตอนตรวจงานรอบสอง **ทับ `.next` ของ dev server ที่เปิดค้างไว้** ทำให้หน้าเว็บ 404
ทุก chunk จนกว่าจะรัน `npm run dev` ใหม่ — ไม่ใช่บั๊กของโค้ด

### ผลการตรวจสอบ (รอบสาม)
| อย่าง | ผล |
|---|---|
| `pytest` | **163 passed / 7 skipped / 0 failed** |
| `npx jest --ci` | **23 suite ผ่าน / 4 พัง (env เดิม), 168 เทสต์ผ่าน 0 ตก** |
| `npx tsc --noEmit` | 9 error ตาม baseline |
| ยิง API จริงกับ DB จริง | create 201 · update 200 · update id ที่ไม่มี 404 · delete 200 · delete ซ้ำ **404** · synonym สร้างพร้อม term · settings โหลดได้ไม่มี 406 · **ลบ probe ออกครบ ไม่มีขยะค้างใน DB** |

---

## ✅ Session 29 ส.ค. 2569 (รอบสอง) — แก้ status mismatch, ลบ /reports, เก็บกวาดของตาย

ทำตามลำดับที่รอบก่อนเสนอไว้ครบทั้ง 4 ข้อ บนสาขา `fix/status-mismatch-and-page-cleanup`
(commit งานค้าง 24 ไฟล์ของรอบก่อนเป็น 5 commit ก่อนเริ่ม)

### 1. status mismatch — จุดเดียว แก้ได้ 3 หน้า
- [x] `utils/product-status.ts` (ใหม่) — `ProductStatus` + `PENDING_REVIEW_STATUSES`
      **แยกไฟล์เพราะ `utils/supabase.ts` สร้าง client ตอน import** โค้ดฝั่ง server และเทสต์
      จึงอ้างค่าคงที่ได้โดยไม่ต้องมี env ของ client
- [x] `getDashboardStats` นับสองด่านจริง (368) · `getProducts` รับ array แล้วใช้ `.in()`
- [x] `POST /api/products` เคยสร้างสินค้าเป็น `'pending'` = มองไม่เห็นทุกหน้า → `pending_review_category`
- [x] `__tests__/api/products/route.test.ts` เดิมทดสอบแต่ fixture ของตัวเอง เขียนใหม่ให้ยิง route จริง
- [x] `jest.setup.js` mock framer-motion เป็นรายการแท็กตายตัว เจอ `motion.tr` แล้วพัง → เปลี่ยนเป็น Proxy

### 2. `/products` เป็นหน้าดูสตอกอย่างเดียว
- [x] ตัดปุ่ม approve/reject ออก สินค้าที่ยังรอตรวจแสดงป้ายและลิงก์ไป `/data-quality` แทน
- [x] **เจอบั๊กที่ใหญ่กว่าที่คิด:** `getProducts` ดึง 50 แถวมากรองในเบราว์เซอร์ = ค้นได้แค่ 50 ตัวล่าสุด
      จาก 3,103 → เพิ่ม `searchProducts()` (ค้น/กรอง/แบ่งหน้าที่ Postgres) + `getProductStatusCounts()`
- [x] คำค้นถูกตัด `, ( ) * % \` ทิ้งก่อนเข้า `.or()` เพราะอักขระพวกนี้เป็นไวยากรณ์ของ PostgREST

### 3. ลบ `/reports` ยุบเข้าหน้าแรก — ไม่เหลือเลขปลอมสักตัว
- [x] ลบทั้งหน้า (229 บรรทัด) + เมนู + `e2e/report-dashboard.spec.ts`
- [x] หน้าแรกเองก็มีเลขปลอม: `Accuracy 99.8%`, `Latency 12ms`, ป้าย `+8.2%/+4.1%/+12.5%` → ลบหมด
- [x] ตัวเลขใหม่มาจาก DB ทั้งหมด: งานค้างแยกด่าน (147/221), คู่ซ้ำ 1,781 (คนตัดสินแล้ว 1,381),
      ตรวจวันนี้นับจาก `review_history`, และ **AI ตรงกับคน 79.6%** จาก function ใหม่
      `recheck_agreement_stats()` (migration `20260829000000`)
- [x] **ตั้งใจไม่โชว์ 72.3%** — มาจากการรันเทสต์กับ test split ไม่ใช่ค่าที่ query ได้ ถ้า hardcode ไว้ก็เน่าซ้ำรอยเดิม
- [x] แก้ลิงก์ตายบนหน้าแรก 2 จุด (`/synonyms` ที่ยุบไปแล้ว, ปุ่มรีวิวที่ชี้ไป `/products`)

### 4. ลบของตาย
- [x] `PendingTab` + `ApprovalStep` + `CategorySelector` (757 บรรทัด) และ route `pending` /
      `process` / `process-local` / `process-storage` / `approve` — เหลือ `commit` เส้นเดียว
- [x] `/import` เหลือ Wizard + ประวัติการนำเข้า

### 🔍 สองบั๊กที่เจอจากการเปิดเบราว์เซอร์จริง (เทสต์จับไม่ได้ เพราะมันเงียบสนิท)
- **`recheck_agreement_stats()` เรียกไม่ได้จากหน้าเว็บ** — migration แรก grant ให้แค่
  `authenticated`/`service_role` แต่หน้าแรกเป็น client component ใช้ anon key → `42501 permission denied`
  แก้ด้วย migration `20260829000001` (grant anon — ไม่เพิ่มการเปิดเผย เพราะ function เป็น SECURITY INVOKER
  บนสองตารางที่ anon อ่านทีละแถวได้อยู่แล้ว)
- **ประวัติการนำเข้าว่างเปล่าถาวร** — `ImportHistory` อ่านตาราง `imports` ตรงๆ ด้วย anon key
  แต่ migration `20260828000000` จำกัด SELECT ไว้ที่ editor/admin → ได้ array ว่าง **ไม่มี error**
  แก้ด้วย `GET /api/import/history` ที่ใช้ service role

### ⚠️ ยังค้าง (รากเดียวกัน แต่อยู่นอกขอบเขตที่ตกลงกันรอบนี้)
~~`/settings` อ่าน/เขียน `system_settings` ด้วย anon key~~ — **แก้แล้วในรอบสาม** (`/api/settings`)
(ตารางที่จำกัดสิทธิ์เหลืออีก: `product_attributes` — `getProducts`/`getProduct` ยัง embed มาด้วย
จะได้ array ว่างเงียบๆ เหมือนกัน แต่ตอนนี้ยังไม่มีหน้าไหนแสดงผลจริง)

### ผลการตรวจสอบ
| อย่าง | ผล |
|---|---|
| `npx jest --ci` | **19 suite ผ่าน / 4 พัง (env เดิม), 152 เทสต์ผ่าน 0 ตก** (ก่อนเริ่ม: 14 ผ่าน/4 พัง 134 เทสต์) |
| `npx tsc --noEmit` | **9 error ตาม baseline** (เหลือแต่ `e2e/` + `__tests__/integration/`) |
| `npm run build` | ผ่าน |
| เบราว์เซอร์จริง + DB จริง | หน้าแรกขึ้น 368 (147/221), 3,103, 1,781, **79.6%** · `/products` ค้น "ยาสีฟัน" ได้ 46 จาก 3,508 (ตรงกับ SQL) · `/import` มีประวัติจริง · ไม่มี console error |

> ทุกอย่างเขียนแบบ TDD — เทสต์ที่แดงก่อนแล้วค่อยแก้โค้ด (ยกเว้นการลบไฟล์ตาย)

---

## ✅ Session 29 ส.ค. 2569 — ตรวจหน้าเพจ/คอมโพเนนต์ทั้งแอป แล้วแก้บั๊ก Import Wizard

ตรวจ 9 หน้าและ 26 คอมโพเนนต์ พบบั๊กจริง 4 ข้อ กระจุกอยู่ใน Import Wizard ซึ่งเป็นเส้นทางหลักที่เขียนข้อมูลลงฐานข้อมูล

### 🔴 กันบันทึกซ้ำ (ข้อที่หนักที่สุด — เขียนข้อมูลผิดลง DB จริง)
แถบขั้นตอนให้กดย้อนกลับได้ กลับไปขั้นตรวจของซ้ำแล้วเดินหน้าใหม่ = `commitDedup` ยิงรอบสอง
และ route ใช้ `.insert()` เปล่า ไม่มี guard → ได้ `imports` ใหม่ทั้งใบ + `products` ซ้ำทุกแถว
ซึ่งย้อนกลับไปทำให้การตรวจของซ้ำรอบหน้าเพี้ยนตามไปด้วย
- [x] `WizardTab.tsx` — `wizard_run_id` หนึ่งค่าต่อหนึ่งรอบ ส่งไปกับทุก commit เปลี่ยนใหม่เมื่อกดเริ่มใหม่เท่านั้น
      **มี fallback ให้ `crypto.randomUUID`** เพราะ LAN เข้าผ่าน `http://192.168.x.x` ไม่ใช่ secure context ฟังก์ชันนี้จะเป็น `undefined`
- [x] `app/api/import/commit/route.ts` — เช็ค `metadata->>wizard_run_id` **ก่อน** `embedAll` (ซึ่งกินเวลานาน เป็นช่องให้กดซ้ำ)
      เจอแล้วคืนผลของ batch เดิมพร้อมคีย์ `products` ครบ (ขั้นจัดหมวดใช้ทำ map ชื่อ → id)
- [x] migration `20260828000004` — unique index บน `(metadata->>'wizard_run_id')` เพราะลำพัง SELECT-แล้ว-INSERT ยังแข่งกันได้
      route ดัก `23505` แล้วคืนผลของ batch ที่ชนะแทนการโยน error
- [x] **กับดักที่เกือบพลาด:** `.update()` ตอนจบเขียนทับ `metadata` ทั้งก้อน ถ้าไม่ใส่ `wizard_run_id` กลับไปด้วย คีย์จะหายและ guard ตายตั้งแต่รอบแรก
- [x] `product_category_suggestions` ก็ insert ซ้ำได้ → ล้างของ batch เดียวกันก่อน insert

### 🔴 หน้าสรุปโชว์ผลของรอบก่อน / ล้มเหลวแบบเงียบ
- [x] `onReset` ไม่ได้ล้าง `saveResult`/`saveError` → รอบถัดไปที่บันทึกพลาดจะเอาหมวดหมู่ไปแปะสินค้าของ batch เก่า
- [x] `commitCategories` เคย `return` เงียบ ๆ 2 จุด ผู้ใช้เห็น "บันทึกเข้าฐานข้อมูลแล้ว" ทั้งที่หมวดหมู่ไม่ลง DB เลย → ขึ้น `saveError` ทั้งสองกรณี

### 🔴 ปุ่มรีวิวของซ้ำเป็นปุ่มหลอก
`handleBulkAction` มีบรรทัดเดียวคือล้างการเลือกทิ้ง ปุ่ม "รวมเป็นของชิ้นเดียวกัน"/"แยกเป็นของใหม่" ไม่เปลี่ยน `_bucket` เลย
และไม่มี action รายตัว → ทุกอย่างในโซนรีวิวออกไปเป็น `'review'` เหมือนเดิมหมด ช่องค้นหาก็ไม่มี `onChange`
- [x] `DeduplicationStep.tsx` — เปลี่ยนเป็นตรวจทีละรายการ + คีย์ลัด `A`/`D`/`S` และลูกศร **รวมผังแป้นไทย `ฟ`/`ก`/`ห`**
      ยกแพตเทิร์นมาจาก `DeduplicationTab.tsx` (หน้าตรวจของซ้ำในคลัง) ให้ผู้ใช้ไม่ต้องจำสองชุด
- [x] **ต่างจากต้นแบบตรงที่ยิง API รายตัวไม่ได้** — สินค้ายังไม่มีอยู่ใน DB เพิ่งถูกสร้างตอน commit จึงเก็บผลตัดสินใน state ก่อน

### 🧹 ล้างบ้าน
- [x] `types/import.ts` — `WizardItem` / `DedupResults` / `SaveResult` คุมข้อมูลที่ไหลผ่าน 5 ขั้น
      เลิกใช้ `}: any)` ใน 3 คอมโพเนนต์ **พอใส่ type แล้วเจอจุดหละหลวมที่ `any` บังไว้ทันที 8 จุด** (เช่น `_confidence` อาจ undefined)
      `DedupBucket` ดึงมาจาก `utils/price.ts` ที่มีอยู่แล้ว ไม่ประกาศซ้ำ
- [x] ลบ dead component 5 ไฟล์ (2,337 บรรทัด) ที่ถูกเขียนแทนลงในหน้าไปแล้ว — **เก็บ `HybridSearch.tsx` ไว้** เพราะไม่ได้ถูกแทน
      เป็นฟีเจอร์ค้างที่ยังไม่ต่อเข้าแอป และ `settings/page.tsx` ยังมีตัวตั้งค่า `hybridSearchEnabled` รออยู่

### 🧪 เทสต์ที่เคยเชื่อไม่ได้
- [x] ลบ 4 suite ที่ "ผ่าน" แต่ **นิยาม mock component ในไฟล์เทสต์เองแล้ว render อันนั้น** (แก้โค้ดจริงพังยังไงก็ยังเขียว)
- [x] เขียน `ColumnMappingStep.test.tsx` ใหม่ทั้งไฟล์ และแก้ `WizardLayout.test.tsx` (assert ข้อความ UI ที่ถูกรื้อไปแล้ว)
- [x] เพิ่ม `WizardTab.test.tsx` (6), `Import/DeduplicationStep.test.tsx` (10), `api/import/commit.test.ts` (5) คุมบั๊กทั้ง 4 ข้อ
- [x] `jest.setup.js` — polyfill `AbortSignal.timeout` (jsdom ไม่มี ทำให้ `DeduplicationStep` ตกไปทาง fallback สุ่ม เทสต์เลยผ่านบ้างไม่ผ่านบ้าง)
      และกัน `window` ให้เทสต์ API route รันบน environment `node` ได้

### ผลการตรวจสอบ
| อย่าง | ก่อน | หลัง |
|---|---|---|
| `npx jest --ci` | 12 ผ่าน / 8 พัง, 20 เทสต์ตก | **14 ผ่าน / 4 พัง, 0 เทสต์ตก** (4 ที่เหลือต้องใช้ Supabase credentials) |
| `npx tsc --noEmit` | 11 error | **9 error** (เหลือแต่ใน `e2e/` + `__tests__/integration/` ตาม baseline) |
| ยิง commit ซ้ำด้วย run id เดิมบน DB จริง | ได้ 2 batch / 4 แถว | **1 batch / 2 แถว, ครั้งที่สองคืน `reused: true`** |

### ⚠️ ยังค้างอยู่ (ไม่ได้เกิดจากงานรอบนี้)
- **ชุด e2e เน่าทั้งชุด** — `npx playwright test` ผ่าน 2 จาก 20 specs assert ข้อความอย่าง
  `เลือกวิธีการ Import` ที่**ไม่มีอยู่ในโค้ดแล้ว** และ `real-user-workflows.spec.ts` collect ไม่ผ่านเลย
  เพราะ import `__tests__/setup/database-setup.ts` ที่ throw เมื่อไม่มี env — เป็นปัญหาเดียวกับ 4 jest suite ที่เหลือ
  (playwright ไม่ได้โหลด `.env.local`) **ควรเป็นงานรอบถัดไป**
- `__tests__/api/products/route.test.ts` ยังเป็นเทสต์ที่ทดสอบแต่ฟังก์ชันสร้าง fixture ไม่ได้แตะ route จริง
- `any` ที่เหลือ ~56 จุดใน API routes และ `icon: any` (ตั้งใจไม่แตะ เพื่อให้ diff รีวิวได้)

---

## 🔎 ผลตรวจ 9 หน้า (29 ส.ค. 2569) — ✅ **แก้ครบแล้วในรอบสอง (ดูหัวข้อบนสุด)** เก็บไว้เป็นบันทึกว่าเจออะไร

ตรวจครบทั้ง 9 หน้าหลังแก้บั๊ก wizard เสร็จ ข้อสรุป: **จำนวนหน้าไม่ใช่ปัญหา
แต่ 4 หน้าแสดงข้อมูลผิดหรือว่างเปล่าถาวร** ซึ่งอันตรายกว่า เพราะคนตัดสินใจจากตัวเลขที่ไม่จริง

### 🔥 ปัญหาราก: `status` ไม่ตรงกัน 2 ชุด (จุดเดียว พัง 3 หน้า)

UI เก่าเชื่อว่าสถานะคือ `'pending'` แต่ pipeline จริงที่ `commit/route.ts` เขียนใช้
`pending_review_category` / `pending_review_dedup` — **ไม่มีสินค้าสักตัวที่ status เป็น `'pending'` ในฐานข้อมูล**

| จุดที่ยังใช้ `'pending'` | ผลที่เกิด |
|---|---|
| `app/products/page.tsx:56` (default filter) | เปิดหน้ามาว่างเปล่า |
| `app/products/page.tsx:206` (ตัวนับ) | ขึ้น 0 เสมอ |
| `app/products/page.tsx:413` (เงื่อนไขปุ่ม) | ปุ่ม approve/reject ไม่มีวันโผล่ |
| `utils/supabase.ts:753` (`getDashboardStats`) | หน้าแรกนับงานค้าง 0 ทั้งที่จริงมี **368** |

### หน้าที่มีปัญหา เรียงตามความอันตราย

1. **🔴 `/reports` ปลอมทั้งหน้า** — ไม่มี `fetch` สักบรรทัด มีแต่ `setTimeout(800)` ที่คอมเมนต์เขียนว่า
   *"Artificial delay for premium loading feel"* แล้วตามด้วยตัวเลข hardcode 4 ตัวที่ `reports/page.tsx:85-88`
   **โชว์ Overall Accuracy 99.8% ทั้งที่ค่าจริงที่วัดได้คือ 72.3%**
   → บั๊กชนิดเดียวกับ `benchmark_similarity.py` ที่เคยลบไป แต่รอบนี้อยู่บนหน้าจอที่ผู้ใช้เห็นทุกวัน
2. **🔴 `/products` เปิดมาว่างเสมอ** (ราก: status mismatch)
3. **🟠 หน้าแรกนับงานค้าง 0** ทั้งที่มี 368 รายการรอจริง (ราก: เดียวกัน)
4. **🟠 `/import` → แท็บ "รอการอนุมัติ" ตายสนิท** — `api/import/pending/route.ts:27` กรอง
   `suggestion_method='hybrid_ai_preview'` ซึ่ง**คนเขียนค่านี้มีที่เดียวคือ `/api/import/process`**
   ที่ไม่มี UI เรียกแล้ว (เป็นของ `ProcessingStep` ที่ลบไปแล้ว) เช็ค DB แล้วมี **0 แถว**

### ของตายที่ยังค้าง
| อย่าง | ขนาด |
|---|---|
| `PendingTab` + `ApprovalStep` + `CategorySelector` | 757 บรรทัด |
| API routes `process` / `process-local` / `process-storage` / `approve` | 4 เส้น ไม่มี UI เรียก |
| `/reports` ทั้งหน้า | 229 บรรทัด |

> เหลือ import route ที่ใช้จริงเส้นเดียวคือ `commit` — ตรงกับที่เคยบันทึกไว้ว่า "import route ซ้ำ 4 เส้น"

### ✅ ทิศทางที่เจ้าของงานตัดสินใจแล้ว (29 ส.ค.)
- **`/reports`** → **ลบหน้าทิ้ง ยุบเข้าหน้าแรก** ใช้ตัวเลขจริงชุดเดียว
- **`/products`** → เปลี่ยนเป็น **หน้าค้น/ดูสตอกอย่างเดียว ไม่ทำ review** (งานตรวจอยู่ที่ `/data-quality` ที่เดียว)
- ขอบเขตตอนนั้น: **ขอรายงานก่อน ยังไม่ลงมือแก้**

### โครงที่เสนอ (9 → 7 หน้า + `/unlock` ที่ไม่อยู่ในเมนู)
```
/              แดชบอร์ด (ยุบ /reports เข้ามา ตัวเลขจริงชุดเดียว)
/import        Wizard อย่างเดียว (ตัดแท็บที่ตายออก)
/data-quality  ศูนย์รวมงานตรวจ 368 รายการ ← "ที่ทำงาน" จริงของระบบ
/products      ค้น/ดูสตอก 3,103 ตัว อ่านอย่างเดียว
/taxonomy      หมวดหมู่ + synonyms
/ai-brain      ML
/settings      กฎ keyword/regex
```
ที่สำคัญกว่าจำนวนหน้าคือ **งานตรวจมีบ้านเดียว ไม่กระจาย 3 ที่**

### ลำดับที่แนะนำให้ทำต่อ
1. **แก้ status mismatch** — จุดเดียวแก้ได้ 3 หน้า คุ้มที่สุด งานน้อยสุด
2. **จัดการ `/reports`** — ตัวเลขปลอมอยู่บนจอทุกวัน อันตรายเชิงตัดสินใจ
3. **ลบของตาย** — PendingTab + 4 routes เก็บกวาดตามหลัง

### ❓ 2 ข้อที่ยังไม่มีคำตอบ (ต้องถามเจ้าของงาน ตอบจากโค้ดอย่างเดียวไม่ได้)
- `/ai-brain` ควรยุบเป็นแท็บที่ 5 ของ `/data-quality` ไหม — ขึ้นกับว่าใช้เป็นหน้าคุมโมเดลแยกจริงหรือเปล่า
- `/import` เหลือ wizard อย่างเดียวแล้ว ยังต้องมี `ImportHistory` ไหม

---

## ⚠️ สถานะ git ตอนส่งต่อ (29 ส.ค. 2569 รอบสอง)

งานค้าง 24 ไฟล์ของรอบก่อน **commit แล้ว** (5 commit) และงานรอบสองอีก 5 commit
ทั้งหมดอยู่บนสาขา **`fix/status-mismatch-and-page-cleanup`** ยังไม่ merge เข้า `main` และยังไม่ push

migration ที่ apply ลง local DB แล้วและ commit แล้ว: `20260828000004`, `20260829000000`, `20260829000001`

`.mcp.json` มีการแก้ path ของ socraticode จาก `D:\SocratiCode-main\` ไปเป็น path ใน nvm
**ไม่ใช่งานของเซสชันนี้** ไม่ได้แตะ ปล่อยไว้ตามเดิม

---

## ✅ Recently Completed (Session 25-28 ส.ค. 2569 — Classification Accuracy & Working Import Pipeline)

### 📏 สร้างเครื่องวัดที่เชื่อถือได้ (เดิมไม่มีเลย)
- [x] **`src/utils/legacy_dataset.py`** — โหลดข้อมูลเก่า (ไฟล์เป็น UTF-16 หุ้ม cp874 อ่านตรงๆ จะได้ตัวขยะเงียบๆ) + แบ่ง train/test แบบ stratified seed คงที่
- [x] **`tests/integration/test_classification_accuracy.py`** — วัด accuracy จริง และ **skip อัตโนมัติ** ถ้ากฎถูกสกัดจากข้อมูลทั้งหมด (เห็น test set แล้ว) เพื่อไม่รายงานตัวเลขลวง
- [x] **ลบ `tests/benchmark_similarity.py`** — ต้นตอตัวเลข 72% ปลอม

### 🇹🇭 แก้การจัดหมวดหมู่ (25.5% → 72.3%)
- [x] **`src/core/fresh_implementations.py`** — เพิ่ม `tokenize_thai` / `tokens_contain_phrase` / `merge_short_token_runs` (pythainlp) แก้ปัญหา keyword สั้น match กลางคำ เช่น "สี" ใน "ยาสีฟัน" ทำให้ยาสีฟันถูกจัดเป็นสีทาบ้าน
- [x] **`scripts/mine_keywords_from_legacy.py`** — สกัดคีย์เวิร์ดจากข้อมูลที่คนจัดหมวดไว้ เข้า `keyword_rules` **ตัวนี้ให้ผลมากที่สุด (+43 จุด)** เพราะ 58% ของสินค้าอยู่ในหมวดที่ชื่อหมวดไม่ปรากฏในชื่อสินค้าเลย (เช่นหมวดแชมพูมีแต่ชื่อแบรนด์)
- [x] **`src/services/taxonomy_service.py`** — `extract_auto_keywords` เดิมใช้ `.split()` ได้ token ก้อนเดียวติดขนาดมาด้วย ระบบเรียนจาก UI แล้วไม่ได้อะไรเลย
- [x] **migration `20260825000000`** — เพิ่ม taxonomy 4 หมวดหลัก + 63 หมวดย่อยที่ขาด สินค้าเก่า map ได้ครบ 3,103/3,103 (เดิม 45% map ไม่ได้)

### 🔁 ระบบตรวจซ้ำหมวดหมู่ของเก่า
- [x] **`scripts/import_legacy_products.py`**, **`scripts/recheck_legacy_categories.py`**
- [x] **`app/api/recheck/route.ts`** + **`components/data-quality/RecheckTab.tsx`** — แสดงหมวดที่คนจัดคู่กับหมวดที่ AI เสนอ ยืนยันแล้วอัปเดต `products.category_id` ของแถวเดิม เขียน `review_history` (ตารางนี้ไม่เคยมี UI ไหนเขียนเลย) และเรียก `/learn/verify` ให้เรียนต่อ
- [x] **`e2e/recheck-legacy.spec.ts`** — ทดสอบผ่าน Playwright จริง

### 🤖 ML ตรวจซ้ำ — แก้ 4 บั๊กที่ทำให้ใช้งานไม่ได้จริง
- [x] `similarity_matches` **ไม่เคยมีข้อมูลเลย** — `internal_match.py` มีแต่ read ผลสแกนอยู่ใน dict หน่วยความจำ หายทุกครั้งที่รีสตาร์ท → เพิ่ม `scripts/build_similarity_training_data.py`
- [x] `word_overlap` แยกคำด้วยช่องว่าง (ไทยไม่เว้นวรรค) → ใช้ตัดคำจริง
- [x] `brand_similarity` ใช้ลิสต์แบรนด์อิเล็กทรอนิกส์อังกฤษ (iphone, samsung) คืน 0.5 คงที่ทุกคู่ → เทียบ token นำหน้า
- [x] `_fetch_training_data` โดนลิมิต 1000 แถวของ Supabase เสียตัวอย่างไป 344 จาก 1,344 แบบเงียบๆ → ทำ pagination
- [x] model path สัมพัทธ์ ขึ้นกับ CWD → ย้ายไป `model_cache/feedback_model.joblib`

### 📦 Import Wizard — แก้บั๊กที่ทำให้ไม่บันทึกอะไรเลย
- [x] **`app/api/import/commit/route.ts`** — บันทึกจริง แยกสองจังหวะ (`dedup` / `categorize`) **บันทึกตั้งแต่จบขั้นตรวจของซ้ำ** ไม่รอขั้นสุดท้าย เพื่อให้ปิดเบราว์เซอร์กลางคันแล้วไปทำต่อที่หน้า Verify ได้
- [x] `ColumnMappingStep` parse ด้วย `maxRows: 10` เพื่อพรีวิว แต่ส่ง object เดิมไปใช้เป็นข้อมูลจริง → **ไฟล์ 405 รายการถูกประมวลผลแค่ 10** (หน้าจอยังโชว์ 405 เพราะอ่านคนละฟิลด์)
- [x] `DeduplicationStep.onComplete` ส่งข้อมูลดิบกลับ ทิ้งผลแบ่งกลุ่มทั้งหมด → ขั้นถัดไปจึงจัดหมวดสินค้าที่มีในสตอกอยู่แล้วด้วย
- [x] `ProductMatchResult` ไม่เคยคืน id ของสินค้าในคลัง (`id` เป็นเลขลำดับรีวิว) → เพิ่ม `oldProductId` ไม่งั้นเขียน FK ของ `similarity_matches` ไม่ได้
- [x] ทั้งสอง route เดิม**ไม่ใส่ embedding** สินค้าที่เพิ่มผ่าน UI จะมองไม่เห็นในการสแกนครั้งหน้าและถูกนำเข้าซ้ำได้เรื่อยๆ → commit route คำนวณ embedding เป็นชุดก่อนบันทึก
- [x] `CompleteStep` ขึ้นว่า "บันทึกเรียบร้อยแล้ว" ทุกครั้งทั้งที่ไม่เคยเขียน DB เลย → แสดงตัวเลขจริงจากผลตอบกลับ และเตือนถ้าล้มเหลว
- [x] fallback ของขั้นตรวจของซ้ำใช้ `Math.random()` → ใส่การ์ดกันข้อมูลจำลองไม่ให้ลง DB

### 🐛 บั๊กร้ายแรงที่สุดที่เจอ
`internal_match.py` เทียบผลทำนายกับ `FeedbackType.SIMILAR.value` (`'similar'`) แต่โมเดลเทรนจาก `similarity_matches` ซึ่งมีแค่ `'duplicate'`/`'different'` → **เงื่อนไขเป็นเท็จเสมอ ทุกคู่ถูกรายงานว่า "different"** รวมถึงคู่ที่ต่างกันแค่ช่องว่าง (`แขวนเสื้อลวด+หนีบ 99 SM` vs `แขวนเสื้อลวด + หนีบ 99 SM` = 0.96) ถ้าไม่แก้ ผู้ใช้จะนำเข้าสินค้าซ้ำเข้าสตอก มีบั๊กนี้อยู่ 5 จุดใน 3 endpoint

### 🔧 Follow-up หลัง push (28 ส.ค. ต่อเนื่อง)
- [x] **`components/Import/WizardTab.tsx`** — ขั้นจัดหมวด (step 4) เดิมส่งข้อมูลทั้ง 405 แถวเข้า `CategorizationStep` ทั้งที่ 37 แถวถูก reject เป็นของซ้ำไปแล้วและ 146 แถวยังไม่รู้ชะตากรรม (รอคนตัดสินที่ Verify ด่าน 1) แก้ให้กรองเฉพาะ `_bucket === 'new'` ก่อนส่ง — ยืนยันด้วยการอัปโหลดไฟล์ 405 แถวเดิมผ่าน browser จริงคุยกับ backend จริง ได้ผล 37/146/222 ตรงกับที่คาด (ตัวเลขต่างจากรอบก่อน 37/147/221 อยู่ 1 แถวเพราะ threshold model ไม่ deterministic 100% ไม่ใช่บั๊ก)
- [x] **`jest.config.js`** — คีย์ `moduleNameMapping` (พิมพ์ผิด) นอนอยู่ข้าง `moduleNameMapper` (ตัวจริง) โดยไม่มีผลอะไรเลย เพราะ Jest เมิน key ที่ไม่รู้จักเงียบๆ และ `next/jest` ก็ derive alias `@/` จาก `tsconfig.json` ให้อยู่แล้ว รวมเป็นก้อนเดียว — รันเทียบก่อน/หลัง (8 failed / 11 passed ทั้งคู่) ยืนยันว่าไม่กระทบพฤติกรรม เป็นแค่ความสะอาดของ config
- [x] **`docs/architecture/DATABASE_SCHEMA.md`, `REAL_DATABASE_RELATIONSHIPS.md`** — เขียนใหม่ให้ตรงกับ `schema_export.sql` จริง (เดิมค้างที่ 2025-10-04 นับตาราง 14 ทั้งที่จริงมี 15)
- Push แล้วที่ `8e8ab5c0` (4 คอมมิตแยกตามหัวข้อ: wizard fix, jest cleanup, docs rewrite, tsbuildinfo)

### 💰 ราคาขาย: เก็บถึง DB จริง + ใช้ช่วยตรวจของซ้ำ (28 ส.ค. ต่อเนื่อง)
ก่อนหน้านี้ผู้ใช้เลือกคอลัมน์ "ราคาขาย" ตอน map ได้ตั้งแต่ขั้นที่ 1 ของ wizard แต่ค่าหายไปกลางทาง — ยืนยันด้วย query ว่าราคาสินค้าทั้ง 3,508 แถวเป็น NULL 100%
- [x] **`components/Import/DataCleaningStep.tsx`** — เดิมสร้างแค่ `_cleaned_name` ไม่เคยดึงราคาจาก raw row เลย เพิ่ม `price: parsePrice(row[columnMapping.price])` เข้าไปในทุกแถวที่ merge (ทั้ง flow ปกติและ fallback)
- [x] **`components/Import/WizardTab.tsx`** — `commitDedup()` เดิมไม่ใส่ `price` ในสิ่งที่ส่งไป `/api/import/commit` ทั้งที่ backend (`app/api/import/commit/route.ts`) รองรับ field นี้สมบูรณ์อยู่แล้วตั้งแต่แรก (schema + insert มีให้ครบ ไม่เคยต้องแก้ backend เลย)
- [x] **`utils/price.ts`** (ใหม่) — `parsePrice()` (แปลงสตริงราคาที่มีคอมม่า/สัญลักษณ์บาทให้เป็นตัวเลข), `isPriceMismatch()` (ราคาต่างกันเกิน 2 เท่า = mismatch, ข้ามการเช็คถ้าราคาใดราคาหนึ่งไม่มี), `classifyDedupBucket()` (ตัดสิน bucket duplicate/review/new)
- [x] **`components/Import/DeduplicationStep.tsx`** — เพิ่ม `oldPrice`/`_new_price`/`_old_price`/`_price_mismatch` และเปลี่ยนมาเรียก `classifyDedupBucket()` แทน if/else เดิม นโยบาย: ราคาไม่เคยบล็อกการจับคู่แบบเด็ดขาด ใช้แค่ลดชั้นความมั่นใจเฉพาะโซน auto-merge (≥95%) — ถ้าราคาต่างกันเกิน 2 เท่า ดึงลงมาเป็น "ต้องตรวจสอบ" แทน ส่วนโซน 80-94% โชว์ราคาคู่กันเป็นข้อมูลช่วยตรวจ (ไม่เปลี่ยน bucket เพราะคนตรวจอยู่แล้ว) โซน <80% ไม่แตะเลย
- [x] **`src/api/models.py`, `src/api/routers/internal_match.py`** — เพิ่ม `oldPrice` ใน `ProductMatchResult` และ select ราคาสินค้าฝั่งสต๊อกมาด้วย พบและแก้เพิ่ม: จุด fallback ตอน ML ยังไม่ trained ขาด `oldProductId` (บั๊กเดิมที่ไม่มีใครเจอเพราะปกติ ML trained อยู่แล้ว)
- ตั้งใจไม่ทำ: backfill ราคา 3,103 รายการเก่า, แก้ให้ `sku` เหมือนกัน, ใช้ราคาเป็น ML feature จริงจัง, ค้นหาคู่ซ้ำในโซน <80% ด้วยราคา — ทั้งหมดเก็บไว้เป็นงานแยกอนาคตตามที่ตกลงกับผู้ใช้

**การตรวจสอบ:** ยืนยัน Part A (เก็บราคา) จริงผ่าน browser+backend จริง (อัปโหลด CSV ราคา 300/55 → เห็น `products.price = 300.00/55.00` ใน DB ก่อนลบทิ้ง) เนื่องจากบั๊ก 1,000-row (ดูหัวข้อถัดไป) ทำให้ทดสอบ Part B (bucket demotion) ผ่าน live endpoint ไม่เสถียรตอนแรก จึงพิสูจน์ policy ด้วย unit test 16 เคสใน `__tests__/utils/price.test.ts` แทน (ครอบคลุมทุก edge case ของนโยบายที่ตกลงกัน) — `pytest` 160 passed, `jest` ไม่มี suite ใหม่พัง (8 failed เดิมที่รู้อยู่แล้ว)

### 🐛 แก้บั๊ก: ตรวจของซ้ำเทียบกับสต๊อกแค่ ~32% แบบสุ่ม (28 ส.ค. ต่อเนื่อง)
เจอระหว่างทดสอบ Part B ข้างบน — endpoint `/api/v1/match/import-dedup` ดึงสินค้าฝั่งสต๊อกด้วย `.select(...).eq("status","approved")` **ไม่มี `ORDER BY`** และ Supabase/PostgREST จำกัดไว้ที่ 1,000 แถวต่อ request เสมอ ทั้งที่สต๊อกมี 3,103 แถว — พิสูจน์แล้วว่าสินค้าที่ควรแมตช์ตัวเองได้ 100% (`cosine similarity` 0.985) กลับไม่เจอเลยเพราะไม่ได้อยู่ใน 1,000 แถวที่สุ่มมาในการเรียกครั้งนั้น
- [x] เพิ่ม `fetch_all_approved_products()` ใน `internal_match.py` — แบ่งหน้าด้วย `.range()` พร้อม `.order("id")` (จำเป็น! ไม่งั้น Postgres ไม่การันตีลำดับแถวเดิมข้าม request ทำให้แบ่งหน้าแล้วข้ามหรือได้แถวซ้ำได้)
- [x] ใช้ helper นี้แทนของเดิมทั้ง 2 จุด: `deduplicate_imports` (endpoint หลักที่มีบั๊ก ไม่เคยแบ่งหน้าเลย) และ `scan_internal_duplicates` (เดิมแบ่งหน้าอยู่แล้วแต่ไม่มี `.order()` เหมือนกัน เลยรวมให้ใช้โค้ดเดียวกัน)
- **ยืนยันจริง:** เรียก `fetch_all_approved_products()` ตรงๆ ได้ 3,103 แถว unique ครบ (เดิม endpoint ดึงได้แค่ 1,000) และยิง `/api/v1/match/import-dedup` ซ้ำด้วยชื่อเดิมที่เคยหาไม่เจอ → เจอแมตช์ถูกต้องทันที (0.985, 0.901) `pytest` 160 passed ไม่มี regression
- ยังไม่แก้ (พบแต่ไม่ใช่บั๊กแบบเดียวกัน เสี่ยงต่ำกว่า เก็บไว้ก่อน): `ml_feedback_learning._fetch_training_data()` และ `scripts/build_similarity_training_data.py` มีการแบ่งหน้าอยู่แล้วแต่ก็ไม่มี `.order()` เหมือนกัน — ควรเพิ่มให้ครบเป็นงานเล็กๆ ถัดไป

### 🔐 ER/Schema Audit → 4 Migration แก้ RLS/FK/Index (28 ส.ค. ต่อเนื่อง — เซสชันคู่ขนาน check-products-db)
สำรวจ schema ทั้ง 15 ตารางแบบ read-only (2 Explore agent ไล่ migration ทั้งหมด + ไล่โค้ดจริงว่าตารางไหนถูกใช้งานจริง/ตายแล้ว) สรุปว่าตารางหลัก (`products`/`taxonomy_nodes`/`similarity_matches`) ออกแบบดีตอบโจทย์ธุรกิจจริง แต่เจอช่องโหว่ RLS ที่ยังไม่มีใครรู้:
- [x] **พบร้ายแรงสุด:** `system_settings` **ไม่เปิด RLS เลย** + ให้สิทธิ์ `anon` (ไม่ต้อง login) `INSERT/SELECT/UPDATE/DELETE/TRUNCATE` เต็ม — ยืนยันกับ DB จริง ปลอดภัยอยู่ตอนนี้เพราะแอปใช้ service-role key เท่านั้น แต่เป็นระเบิดเวลา
- [x] พบ 8/15 ตาราง เปิด RLS แต่ **0 policy** (`keyword_rules`, `regex_rules`, `product_category_suggestions`, `product_attributes`, `similarity_matches`, `review_history`, `imports` + `system_settings` ข้างบน) — วันที่มีอะไรเรียก Supabase ด้วย key ที่ไม่ใช่ service-role ตารางพวกนี้จะว่างเปล่าเงียบๆ หรือใช้งานไม่ได้เลย
- [x] พบ 16 คอลัมน์ attribution (`created_by`/`updated_by`/`reviewed_by`) ไม่มี FK ไป `auth.users`, และ `products.import_batch_id` ไม่มี FK ไป `imports.id` (ตรวจกับ DB จริง: ไม่มีข้อมูลขาดหาย เพิ่มได้ทันทีไม่ต้อง backfill)
- [x] พบ index ซ้ำซ้อน 2 คู่บน `taxonomy_nodes` (ivfflat embedding ซ้อนกัน 2 ตัว lists=100/20, GIN keywords ซ้ำ) + code index ซ้ำกับ unique constraint
- [x] พบบั๊ก `ml_training_history` policy insert/delete comment เขียนว่า "service_role only" แต่เงื่อนไขจริงเป็น `USING(true)` — เปิดกว้างจริง ขัดกับ comment
- [x] สร้าง 4 migration แก้ครบ: `20260828000000_fix_rls_gaps.sql`, `20260828000001_add_missing_foreign_keys.sql`, `20260828000002_cleanup_redundant_indexes.sql`, `20260828000003_fix_ml_training_history_policy_bug.sql`
- **ยืนยันแล้ว:** apply เข้า local DB สำเร็จ (`npx supabase migration up --local --include-all`), query `pg_policies`/`pg_constraint`/`pg_indexes` ตรงตามที่ตั้งใจทุกจุด (ไม่มีตารางไหนเปิด RLS แล้วไม่มี policy อีกเลย, FK รวม 36 ตัวถูกต้องครบ, index เหลือตัวเดียวต่อชนิดตามแผน), `EXPLAIN` ยืนยัน query vector ยังใช้ index ที่เหลือถูกต้อง, `pytest tests/integration/` ผ่าน 20 passed/6 skipped/1 failed — ตัวที่ fail (`test_internal_scan`) เป็น test timeout 60s ของ scan ที่ใช้เวลาจริง 74s ไม่เกี่ยวกับ schema ที่แก้ (เช็ค task status ตรงๆ พบว่า scan เสร็จสมบูรณ์ถูกต้อง 114 คู่)
- ไม่ทำ (นอกขอบเขต แจ้งผู้ใช้ไว้แล้ว): จัดระเบียบ `system_settings` ที่ปนสองแบบ (JSONB blob + key/value) รอ audit โค้ดแอปที่อ่านคอลัมน์ blob ก่อน; cleanup 4 route insert สินค้าเก่าที่ตายแล้ว (`process`, `process-local`, `process-storage`, `approve`) เป็นหนี้เทคนิคแยกจาก schema
- ก่อนลงมือ เช็คกับเซสชันคู่ขนาน `check-products-e3` แล้วว่าไม่ชนไฟล์กัน (เขาไม่แตะ migrations/RLS) — ยังไม่ commit ไฟล์ migration ทั้ง 4 นี้

---

## ✅ Recently Completed (Session 31 พ.ค. 2569 — Deduplication Clean Refactor & Bug Fixes)

### 🧹 Clean Refactor & Separation of Concerns (Deduplication)
- [x] **`DeduplicationTab.tsx` (Frontend)** — ลบโหมดอัปโหลดไฟล์ (โหมด `'file'`) และความปลอดภัยในการเรียก Supabase Edge function ออกทั้งหมด ปรับปรุงหน้านี้ให้โฟกัสที่การทำความสะอาดคลังสินค้าเดิมภายในระบบ (Internal Catalog Audit) แบบ 100% ป้องกัน UX ทับซ้อนกับหน้า Import Wizard
- [x] **`scripts/complete_deduplication_pipeline.py`** — ลบสคริปต์ CLI ตัวนี้ออกอย่างถาวรตามความประสงค์ของคุณกานเพื่อความสะอาดเรียบร้อย
- [x] **`src/services/human_feedback_system.py`** — ลบคลาส SQLite (`HumanFeedbackDatabase`), คลาส Batch CLI (`ProductDeduplicationSystem`, `HumanReviewInterface`) และลบฐานข้อมูล SQLite ท้องถิ่น `human_feedback.db` ทิ้งทั้งหมด เพื่อหันมาพึ่งพา Supabase standard database เต็มตัวเป็น Single Source of Truth
- [x] **คงรักษา Enums/Dataclasses** — คงเหลือ `FeedbackType`, `ProductComparison` และ `UniqueProduct` ใน `human_feedback_system.py` เพื่อให้ระบบ ML และ API ในโปรเจกต์เรียกใช้งานร่วมกันได้อย่างสมบูรณ์แบบ

### 🐛 Bug Fixes & Stable Testing Matrix
- [x] **แก้ Bug** `ImportError` ใน `src/services/ml_feedback_learning.py` โดยลบ import ตกค้างของคลาสที่ถูกลบออกไปเรียบร้อยแล้ว 100%
- [x] **แก้ Bug** `ReferenceError: ZapIcon is not defined` ใน Next.js `DeduplicationTab.tsx` ด้วยการนำเข้า `Zap` จาก `lucide-react` และปรับการใช้งานปุ่มสแกนให้แสดงผลถูกต้อง
- [x] **ปรับปรุง Unit/Integration Tests** — แก้ไข `test_cleaned_text_system.py` และ `test_deduplication_system.py` เพื่อให้ทดสอบเฉพาะ Component ที่มีอยู่จริง (NLP clean และ Enums) และลบ High-Unicode Emojis ออกทั้งหมดเพื่อป้องกัน Error การเข้ารหัส CP874 บน terminal Windows PowerShell รันผ่านได้สำเร็จ 100%

---

## ✅ Recently Completed (Session 30 พ.ค. 2569 — ML Integration)

### 🧠 ML Continuous Learning Pipeline
- [x] **`src/services/ml_feedback_learning.py`** — Refactor `ContinuousLearningSystem` ให้ดึงข้อมูลจาก Supabase `similarity_matches` (reviewed=true) แทน SQLite เดิม
- [x] **แก้ Bug** `ThaiTextProcessor.preprocess()` → `process()` ใน ML service และ internal_match router
- [x] **`src/api/dependencies.py`** — เพิ่ม `get_ml_learning_system()` เป็น Global Singleton ใน `app_state`
- [x] **`src/api/routers/learn.py`** — เพิ่ม `GET /api/v1/learn/status` (ดึงสถิติโมเดล + Feature Importance) และแก้ `POST /api/v1/learn/retrain` ให้ใช้ Singleton
- [x] **`src/api/routers/internal_match.py`** — เพิ่ม Stage-2 ML Inference: กรองคู่ที่ ML มั่นใจว่าเป็นคนละชิ้น (confidence > 0.6) ออกจากผลการสแกน
- [x] **รัน Migration SQL:** `20260530100000_add_ml_training_history.sql` สร้างตารางประวัติการเทรน

### 🖥️ AI Brain Dashboard (Frontend)
- [x] **`taxonomy-app/components/Layout/Sidebar.tsx`** — เพิ่มเมนู "สมองกล AI" (BrainIcon) ลิงก์ `/ai-brain`
- [x] **`taxonomy-app/app/ai-brain/page.tsx`** — **[NEW]** หน้า Dashboard พรีเมียม 3 ส่วน: Top Stats, Feature Importance (Animated Bar), Control Center
- [x] **`taxonomy-app/components/data-quality/DeduplicationTab.tsx`** — เพิ่มปุ่ม "เริ่มสอน AI จากประวัติ (Retrain Model)" ใต้ปุ่มสแกน

---

## ✅ Previously Completed (Session 26 พ.ค. 2569)

### 🗂️ Route Consolidation & Tab Container Pattern
- [x] **Sidebar** ลดเมนูหลักให้เหลือ **7 เมนู** (Dashboard, Products, Taxonomy, Data Quality, Import, Reports, Settings)
- [x] **Data Quality Center (`/data-quality`):** รวม 3 หน้าย่อยเป็น Tab เดียว
  - `VerifyTab.tsx` (จากหน้า `/verify`)
  - `DeduplicationTab.tsx` (จากหน้า `/deduplication`)
  - `AutoLearnTab.tsx` (จากหน้า `/auto-learn`)
- [x] **Taxonomy Center (`/taxonomy`):** รวม `/synonyms` เข้าเป็น `SynonymsPanel.tsx` ภายใน Tab
- [x] **Import Pipeline (`/import`):** รวม `/import/wizard` → `WizardTab.tsx` และ `/import/pending` → `PendingTab.tsx`
- [x] **UX Auto-redirect:** เมื่อ Deduplication เสร็จ ระบบพาผู้ใช้ไปยัง Verify อัตโนมัติ
- [x] **Production Build ผ่าน 100%** (`npm run build` ไม่มี Error หลงเหลือ)

### 🐛 TypeScript Bug Fixes ที่แก้ไประหว่าง Build
- [x] `process-local/route.ts` → แก้ `never[]` type และ explicit type annotation ให้ `bestMatch`
- [x] `process-storage/route.ts` → แก้ `error.message` จาก `unknown` type + แก้ Duplicate property key `errors`
- [x] `synonyms/route.ts` → แก้ `name` → `name_th` ให้ตรงกับ `Synonym` Interface
- [x] `SynonymsPanel.tsx` → แก้ `null` → `undefined` สำหรับ `category_id`
- [x] `WizardTab.tsx` → แก้ `ColumnMapping` type ที่ไม่ได้ import
- [x] **Case Sensitivity Fixes:** แก้ `components/import` → `components/Import` และ `components/taxonomy` → `components/Taxonomy`

---

## ✅ Previously Completed (Session 24 พ.ค. 2569)

### 🚀 Magic Import Wizard 5-Step (Frontend Components)
- [x] `UploadAndMappingStep.tsx`, `DataCleaningStep.tsx`, `DeduplicationStep.tsx`, `CategorizationStep.tsx`, `CompleteStep.tsx`

### 🏗️ API Server Modular Refactoring (v4.0)
- [x] แตก `api_server.py` เป็น 10 ไฟล์ใน `src/api/`, แก้ Event Loop Blocking, WebSocket Bug, Memory Leak

---

## 🚧 In Progress / ยังไม่ได้ทำ
- [x] **ทดสอบ E2E:** `pytest tests/integration/test_ml_e2e.py -v` — ผ่าน 30 พ.ย. (ตอนนี้อ่านอย่างเดียว ไม่ retrain โมเดลจริงแล้ว)
- [x] **วัดเกณฑ์คะแนนตรวจซ้ำใหม่** → [ตั๋ว 05](../.scratch/dedup-evidence-and-ml-filter/issues/05-remeasure-score-thresholds.md) — ปิด 6 ธ.ค. (สแกนที่ 0.90 เหลือ 250 คู่ ดู Session 6 ธ.ค.)
- [x] **ให้ AI ช่วยตัดสินคู่ก้ำกึ่ง** → [ตั๋ว 04](../.scratch/dedup-evidence-and-ml-filter/issues/04-llm-judge-ambiguous-pairs-colab.md) — ปิด 6 ธ.ค. ด้วย AI Agent Judge แทน Colab (F1 0.9189, มั่นใจสูง 78/78, เหลือให้คน < 5%)
- [ ] **ขั้น 4 Go-Live:** นำเข้าไฟล์ซัพพลายเออร์จริงล็อตแรก → Verify → POS Export (รอไฟล์จริงจากเจ้าของ)
- [ ] **คู่ที่ AI ยังก้ำกึ่ง** ส่งให้คนตัดสิน (สแกนสตอก 58 คู่ · คิวนำเข้า 16–17 รายการ · `unsure` 6 คู่)
- [ ] **⛔ ติดอยู่ — ยังไม่ต้องรีวิว 635 รายการใน Recheck:** เจ้าของตกลงแล้ว (10 ธ.ค.) ว่า **POS คงหมวดเดิมของสินค้าเก่า ส่วนเครื่องเรียนจากหมวดที่แก้ให้ถูก** แต่ตอนนี้ปุ่มรับใน Recheck (`app/api/recheck/route.ts`) เขียนทับ `products.category_id` ซึ่งเป็นหมวดที่ส่ง POS → ต้องมีช่องหมวดสำหรับการเรียนรู้แยกก่อน ("ทาง A": `products.forward_category_id` + `taxonomy_nodes.replaced_by_id` ออกแบบไว้บนกิ่ง `worktree-wayfinder-ticket02` ตั๋ว 06 ยังไม่อยู่ใน `main`) และกัน Recheck ไม่ให้แก้หมวด POS

---

## 📋 Next Steps
1. **Go-Live ขั้น 4:** นำเข้าไฟล์จริงล็อตแรก → Verify → POS Export (รอไฟล์จริง)
2. ตัดสินคู่ก้ำกึ่งที่ AI Agent Judge ส่งต่อให้คน (ดู In Progress)
3. ~~เพิ่มตาราง `ml_training_history`~~ — **ทำแล้ว** (migration `20260530100000`, เขียนจาก `ml_feedback_learning.py`, อ่านผ่าน `GET /api/v1/learn/history`)
4. ~~อัปเดต `API_ARCHITECTURE.md` ให้สะท้อน ML Layer~~ — **ทำแล้ว** (6 ธ.ค. + 9 ธ.ค. เพิ่ม LogReg/cache reload)
5. 🚀 **การสเกลระบบในอนาคต (Scalability):**
   - [x] pgvector + ดัชนี **HNSW** (`products_embedding_idx`, `taxonomy_nodes_embedding_idx`, migration `20261207000000`) — ทำแล้ว 7 ธ.ค.
   - [ ] ย้ายการสแกนคู่ซ้ำเชิงเวกเตอร์จาก Python RAM (chunked `512`) ไปคิวรีที่ Postgres ด้วย `<=>` — ยังไม่ทำ ไม่จำเป็นจนกว่าสตอกจะโตเกินหลักหมื่น SKU (ตอนนี้ ~3,100)

---

## 💡 System State Summary
- **Frontend (Next.js):** http://localhost:3000 — **8 เมนู** (เพิ่ม AI Brain), Build ✅ (browser URL ต้องเป็น `localhost` ไม่ใช่ `127.0.0.1` กัน CORS/cookie พัง — ดู AGENTS.md § Windows/PowerShell)
- **Backend (FastAPI):** http://127.0.0.1:8000
- **ML Model (ตรวจซ้ำ):** `RandomForestClassifier` (16 features) เทรนจากคู่ `NEEDS_JUDGMENT` ที่คนรีวิวแล้วใน `similarity_matches` + **AI Agent Judge** (`metadata.agent_judge`, `reviewed=false`) · **จัดหมวด:** `LogisticRegression` 384-dim
- **Hybrid Algorithm:** LogReg 85% + Keyword/คำพ้อง 15% (`model_cache/category_logreg.joblib`, fallback L1 centroid) — accuracy วัดจริงล่าสุดอยู่ในตารางด้านบน (ห้าม regress จากค่านั้น — ดู AGENTS.md กฎเหล็กข้อ 6)
- **Embedding Model:** 2 ตัว 384-dim — จัดหมวด `minilm-thai-products-v1` (`EMBEDDING_MODEL_PATH`) / ตรวจซ้ำ `paraphrase-multilingual-MiniLM-L12-v2` (`DEDUP_EMBEDDING_MODEL_PATH`)
- **Model File:** `feedback_model.joblib` (root dir ของ Backend)
- **LAN Access:** http://192.168.1.80:3000

---

## 🎯 Completed Session (11 ต.ค. 2569) — API, Payload & Documentation Overhaul (Tickets 01–08)

ดำเนินการตาม [ADR 0004](adr/0004-two-pillar-single-source-of-truth-types.md) และปิดข้อค้นพบทั้งหมด 29 ข้อ (จาก 30 ข้อใน `findings.md` โดย F-001 ผู้ใช้ตัดสินใจปล่อยไว้) ครอบคลุม 8 Packages ใน [`.scratch/api-fix-implementation/`](../.scratch/api-fix-implementation/map.md):

### 1. Type SSOT Infrastructure (ADR 0004 — Ticket 01)
- สร้างสคริปต์อัตโนมัติ `taxonomy-app/scripts/gen-types.js` ดึง Type จาก 2 เสาหลัก:
  - **Pillar 1:** `types/database.types.ts` ดึงสดจาก PostgreSQL schema (`127.0.0.1:54325`)
  - **Pillar 2:** `types/fastapi.types.ts` ดึงสดจาก FastAPI OpenAPI schema (`127.0.0.1:8000`)
- จัดตั้ง `taxonomy-app/types/index.ts` เป็น Single Source of Truth รวมของแอปพลิเคชัน
- Refactor 25 ไฟล์ทั่วทั้ง frontend เพื่อ import types กลางแทน local interfaces

### 2. FastAPI Dead Code & Error Handling Sanitization (Ticket 02)
- ลบ 8 legacy dead endpoints: `/api/v1/match/single`, `/api/v1/match/batch`, `/api/v1/upload/csv`, `/api/v1/config` (GET/POST), `/api/v1/jobs/{id}`, `/api/v1/jobs`, `/api/v1/results/{id}`
- ลบไฟล์ dead modules: `src/api/routers/jobs.py`, `src/api/custom_websockets.py`, `src/api/routers/match.py`, `src/api/services/background_jobs.py`
- ลบ WebSocket `/ws` และ event publishers ทั้งหมด
- ปรับปรุง root `GET /` ใน `api_server.py` ลบ `/web` (404) และแสดง endpoints ที่ใช้งานจริง
- Sanitize error handling ใน 14 endpoints ของ FastAPI ไม่ให้ส่ง `str(e)` ดิบผ่าน 500 detail (ใช้ `logger.exception` และส่ง generic detail แทน)
- ปรับ Pydantic models ให้เป็น `snake_case` พร้อม Field aliases และ properties เพื่อรองรับ frontend และ backend ร่วมกันอย่างสมบูรณ์

### 3. Supabase Edge Functions & Dead Samples Cleanup (Ticket 03)
- ลบทั้งโฟลเดอร์ `taxonomy-app/supabase/functions/` (ทั้ง 3 ฟังก์ชัน: `generate-embeddings-local`, `hybrid-classification-local`, `product-deduplication`)
- ลบ dead scripts: `taxonomy-app/utils/api.ts`, `taxonomy-app/test_functions.js`, `taxonomy-app/scripts/test-api.js`
- อัปเดต `taxonomy-app/supabase/config.toml` ปิด `[edge_runtime]` และลบ block functions เก่า
- อัปเดต `taxonomy-app/data/README_DATASET.md` ตัวอย่างโค้ดให้ตรงกับ FastAPI และ Supabase จริง

### 4. DatabaseService Dead Code Removal (Ticket 04)
- ลบ 20 write methods และ 7 read methods ที่เป็น dead code ใน `taxonomy-app/utils/supabase.ts`
- กำจัด unused local types และกำหนด generic `<Database>` ให้กับ Supabase client

### 5. Next.js API Routes & Boundary Fixes (Ticket 05)
- เพิ่ม `'/api/recheck'` ใน `GATED_READ_PATHS` ของ `middleware.ts`
- ลบ dead routes: `app/api/products/route.ts`, `app/api/similarity/[id]/route.ts`, dead GET handlers ใน `taxonomy/route.ts` และ `synonyms/route.ts`
- เพิ่ม Zod validation ใน active routes ทั้งหมด
- ตรวจสอบ row update count ใน `POST /api/similarity/resolve` (คืน 404 เมื่อไม่พบสินค้า)
- ปรับปรุง response envelope `{ success: true, data: ..., error?: ... }` สม่ำเสมอทุก route
- ปรับ `StorageImport.tsx` ให้เรียกผ่าน `/api/import/history` แทน PostgREST ตรง

### 6. Supabase Storage Bucket Setup (Ticket 06)
- สร้าง migration `20261011000000_create_uploads_storage_bucket.sql` สร้าง bucket `uploads` ขนาด 50MB
- รัน migration ลงในฐานข้อมูล local PostgreSQL (`54325`) เรียบร้อย
- ยืนยันด้วย integration test `tests/integration/test_storage_connection.py` ผ่าน 100%

### 7. Automated Integration Tests for Active Routes (Ticket 07)
- อัปเดต `tests/integration/test_api_client.py` ให้ทดสอบ active endpoints: `GET /`, `GET /api/v1/health`, `POST /api/v1/clean`, `POST /api/v1/match/scan-internal`, `GET /docs`
- อัปเดต `tests/integration/test_taxonomy_import.py` ให้ทดสอบ active `POST /api/v1/match/import-dedup`
- สร้าง Jest integration tests: `__tests__/api/similarity-resolve.test.ts` และ `__tests__/api/keyword-rules-delete.test.ts` ผ่านครบ 100%

### 8. Documentation Rewrite & Alignment (Ticket 08)
- อัปเดต `AGENTS.md` กฎเหล็กข้อ 7 อนุญาตให้ FastAPI bind `0.0.0.0` สำหรับ LAN
- Rewrite `docs/api/API_ARCHITECTURE.md` ให้สะท้อนสถาปัตยกรรมจริง 5 ชั้น ไร้ Edge Functions
- Rewrite `docs/api/api-reference.md` เป็น Single Source of Truth สมบูรณ์
- ลบ `docs/api/quick-reference.md` และย้าย `API_CORRECTION.md`, `analyze-capabilities.md` เข้า `docs/archive_docs/`
- อัปเดต `taxonomy-app/app/README.md` และ `taxonomy-app/README.md` แสดง 14 active routes (19 handlers) ครบถ้วน


---

## 📏 Measurements moved from AGENTS.md (2026-10-11)

ย้ายมาจาก `AGENTS.md` เพราะเป็น **Status** (ตัวเลขที่วัด ณ วันหนึ่ง) ไม่ใช่ **Rule** ตามนิยามใน `CONTEXT.md` — และเพราะ Antigravity ตัดไฟล์กฎที่เกิน 24,000 ไบต์ทิ้งเงียบๆ เนื้อหาคงไว้ตามเดิมทุกคำ

**RLS — 42 จาก 56 policy ไม่มีวันผ่าน** (นับจาก `pg_policies` 2026-08-30):

| What the policy requires | Count | Can it ever pass? |
|---|---|---|
| `auth.role()` is `taxonomy_editor`/`taxonomy_admin` (INSERT/UPDATE/DELETE ×12 each) | 36 | **No** — Supabase only ever issues `anon`/`authenticated` |
| same, on SELECT (`audit_logs`, `imports`, `product_attributes`, `system_settings`) | 4 | **No** — these four tables read back empty with the anon key |
| `auth.uid() = reviewer_id` | 2 | **No** — there is no user id to match |
| literal `false` (`ml_training_history` INSERT/DELETE) | 2 | No, deliberately |
| open SELECT (`true`, or `auth.role() IS NOT NULL` which `anon` satisfies) | 11 | Yes |
| open INSERT (`true`) | 1 | Yes |

(migration `20261011000000_create_uploads_storage_bucket.sql` เพิ่ม policy บน `storage.objects` หลังวันที่นับ — ตัวเลขข้างบนยังไม่ได้นับใหม่)

**ผลเทสต์ที่วัดเมื่อ 2026-08-30** (branch `fix/status-mismatch-and-page-cleanup` merged into `main`):
- pytest **163 passed / 7 skipped / 0 failed** — but only with FastAPI live on `:8000`; without it 6 integration tests fail
- jest **195 passed / 0 failed**, plus **4 suite-level failures** (`__tests__/integration/*` and `__tests__/setup/database-setup.ts`) that throw at import because jest doesn't load `.env.local`
- `tsc` **2 errors** (was 9 until the dead e2e specs were deleted on 2026-08-30), both in `__tests__/integration/synonym.integration.test.ts`
- **Playwright is half-recovered**: `npx playwright test` in `taxonomy-app/` runs **24 tests in 6 files, 9 pass / 15 fail** (~19 min, chromium only, `workers: 1`). Green and trustworthy: `synonym-management.spec.ts` (6) and `recheck-legacy.spec.ts` (3). Still rotted: `taxonomy-management.spec.ts` and the three `import-*.spec.ts`, which assert testids the app no longer has and navigate to `/import/wizard` and `/synonyms`, both deleted routes
- Three specs were removed on 2026-08-30 rather than repaired — `antigravity-specialist` (no `expect()` at all, so it always passed), `real-user-workflows` (failed to collect), `product-review` (drove approve/reject on a `/products` page that is now read-only). That dropped `tsc --noEmit` from 9 errors to 2

**ผลเทสต์ที่วัดเมื่อ 2026-10-11** (ก่อนเพิ่ม `__tests__/rules/`): jest **294 passed**, 4 suite-level failures ชุดเดิม · `tsc` **2 errors** ชุดเดิม

## 🎯 Completed Session (11 ต.ค. 2569) — เชื่อมกฎให้ทั้ง Claude Code และ Antigravity อ่านตรงกัน + เทสต์บังคับกฎ

- **ข้อเท็จจริงที่ยืนยัน:** Antigravity โหลด `AGENTS.md` ทุกครั้ง (เอกสารใน `~/.gemini/antigravity/builtin/skills/agy-customizations/`) แต่ตัดไฟล์กฎที่เกิน 24,000 ไบต์ และไฟล์ใน `.agents/rules/` ต้องใช้ฟิลด์ `trigger:` ไม่ใช่ `triggers:` แบบที่เคยเขียน
- **เทสต์ใหม่ `taxonomy-app/__tests__/rules/`:** type ตารางห้ามอยู่นอก `types/` · route GET ที่ใช้ admin client ต้องโดน 401 เมื่อไม่ได้ปลดล็อก · `AGENTS.md` ≤ 22,000 ไบต์ · type drift ระหว่าง domain type กับ `*Row` (ตรวจด้วย `tsc`)
- **`.agents/rules/` ทั้ง 6 ไฟล์:** เปลี่ยนเป็น `trigger:` (`rules-ai-agent` = `always_on`) + บรรทัดชี้กลับ `AGENTS.md` + แก้ตัวอย่างที่ขัดกฎข้อ 7–8 · เพิ่ม `rules-legacy-data.md`
- **ย้าย Status ออกจาก `AGENTS.md`** มาไว้หัวข้อด้านบน
- **type drift ที่เทสต์ใหม่จับได้ทันที 4 ตัว → แก้แล้ว** (เจ้าของเลือกให้ DB กัน ไม่ใช่ไล่เช็ก null ในโค้ด): migration `20261011000001_not_null_pair_and_suggestion_refs.sql` ใส่ `NOT NULL` ให้ `similarity_matches.product_a_id/product_b_id`, `product_attributes.product_id/attribute_type` (ไม่มีแถว null อยู่เลยก่อนลง) + `npm run gen:types` ใหม่ + เพิ่ม `embedding` ใน `TaxonomyNode` → `tsc` กลับเหลือ 2 errors ชุดเดิม · **`product_category_suggestions.suggested_category_id` ตั้งใจปล่อยให้เป็น null ได้** (ลง `NOT NULL` ไปแล้วแต่ถอยกลับ): `scripts/recheck_legacy_categories.py` บันทึกแถวที่ไม่มีหมวดเมื่อ AI ไม่มีคำตอบ ฝั่ง type จึงแก้ `ProductCategorySuggestion.suggested_category_id` เป็น `string | null` แทน
- **รอบต่อมา (เย็น 11 ต.ค.) อุดช่องประวัติ migration:** `migration repair --status applied` ให้ `20261011000000` + `20261011000001` (ลงไปแล้วแต่ไม่ได้จด) · migration ใหม่ `20261011000002_drop_public_upload_policy.sql` ลบ policy INSERT ของ `public` บน bucket `uploads` (ไม่มีใครอนุมัติ แอปไม่ได้ใช้ — คำตัดสิน F-024 อนุมัติแค่ "สร้าง bucket") ลงผ่าน `supabase migration up` ตามช่องทางที่ถูก · policy SELECT ยังอยู่ (UI ดาวน์โหลดผ่าน anon — นับรวม F-001) · เพิ่มกฎใน `AGENTS.md` § Supabase / Database (ลง migration ผ่าน CLI เท่านั้น + ค้นผู้เขียนก่อนใส่ `NOT NULL`) + เทสต์ `tests/integration/test_migration_history.py` (ไม่ติด marker `db` โดยตั้งใจ เพราะ `pytest.ini` ตัด `db` ทิ้งโดยค่าเริ่มต้น — ข้ามเองเมื่อ DB ปิด) + คำ "ไม่มีคำตอบ" ใน `CONTEXT.md`
- **ผลเทสต์หลังรอบนี้:** pytest **202 passed / 7 skipped / 0 failed** · jest `__tests__/rules` 9/9 · `tsc` 2 errors ชุดเดิม
- **ลง migration ด้วย psycopg2 ตรง ไม่ใช่ `supabase migration up --include-all`** เพราะ `20261011000000_create_uploads_storage_bucket.sql` ของรอบก่อน**ยังไม่อยู่ในประวัติ migration** (bucket มีอยู่ใน DB แล้ว แต่ลงนอกระบบ migration) ถ้าใช้ `--include-all` มันจะถูกรันซ้ำไปด้วย — ต้องตรวจ policy `anon` บน `storage.objects` ของมันก่อน · migration ใหม่ของรอบนี้ก็ยังไม่อยู่ในประวัติเช่นกัน แต่รันซ้ำได้ปลอดภัย
- **ยังเปิด:** F-001 (อ่านทั้ง DB ผ่าน `/api/supabase/*` โดยไม่ปลดล็อก) และ tunnel ยังรันอยู่ ณ เย็น 11 ต.ค.
