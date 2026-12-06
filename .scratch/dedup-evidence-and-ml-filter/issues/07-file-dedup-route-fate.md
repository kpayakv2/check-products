# 07: เก็บหรือลบ `/api/v1/match/file-dedup` และ Edge Function `product-deduplication`

**Labels:** `wayfinder:grilling`, `cleanup`
**Parent:** [แผนที่](../map.md)
**Blocked by:** —
**Assignee:** —
**Status:** closed (2026-12-06)
**เปิดเมื่อ:** 2026-11-30 (จาก grilling ตั๋ว 02)

## ที่มา

`/file-dedup` (`internal_match.py` `deduplicate_files`) ยังมีตัวกรอง ML แบบเดิม (`conf > 0.6 → continue` ~บรรทัด 598) ซึ่งตั๋ว 02 ตัดสินไม่แตะตาม ADR 0002: ผู้เรียกเดียวคือ Edge Function `product-deduplication` ที่ไม่อยู่ใน `supabase/config.toml` และฝัง `http://127.0.0.1:8000` ซึ่งใน Edge Runtime ชี้กลับตัวมันเอง จึงน่าจะใช้งานไม่ได้อยู่แล้ว ไม่มีหน้าไหนในแอปเรียก

กติกา API ใน `AGENTS.md`: "ทุก endpoint ต้องมีผู้เรียกในแอป หรือมีบรรทัดในเอกสารว่ามีไว้ให้สคริปต์ใช้ ไม่งั้นลบ"

## คำถาม

1. ลบทั้ง route + Edge Function + ส่วนใน `docs/api/api-reference.md` + `types/fastapi.types.ts` (gen:types) หรือ
2. เก็บไว้ แต่แก้ให้ไม่ซ่อนคู่แบบเดียวกับตั๋ว 02 และเขียนในเอกสารว่าใครใช้

---

## ปิดตั๋ว (2026-12-06) — ทำตามมติ Swarm (ทางเลือก 1: ลบ)

1. **ข้อเท็จจริงที่ตรวจพบ:** Edge Function `product-deduplication` ถูกลบตั้งแต่ `2026-10-11` (`c46dcc9f`) และ caller ของ `/api/v1/match/file-dedup` ทั่วทั้งรีโป = `0` จุด
2. **สิ่งที่แก้ไข:**
   - ลบ `@router.post("/file-dedup")`, `parse_csv`, `import csv`/`io` ใน `src/api/routers/internal_match.py`
   - ลบ `FileDeduplicationRequest`, `FileDeduplicationStats`, `FileDeduplicationResponse` ใน `src/api/models.py` (คง `ProductMatchResult` ไว้ให้ `/import-dedup`)
   - ลบ `"file_dedup"` ใน `src/api/api_server.py` และ `FileDeduplicationRequest`/`FileDeduplicationResponse` ใน `taxonomy-app/types/index.ts`
   - ลบโฟลเดอร์ว่าง `taxonomy-app/supabase/functions/` และ regenerate `taxonomy-app/types/fastapi.types.ts` ด้วย `openapi-typescript`
   - อัปเดต `docs/api/api-reference.md` และ `docs/adr/0002-numeric-veto-before-ml-matching.md`
3. **ผลตรวจ:** `POST /api/v1/match/file-dedup` คืน `404` · `npx tsc --noEmit` และ `type-drift.test.ts` ผ่านปกติ
