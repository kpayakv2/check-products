# 07: เก็บหรือลบ `/api/v1/match/file-dedup` และ Edge Function `product-deduplication`

**Labels:** `wayfinder:grilling`, `cleanup`
**Parent:** [แผนที่](../map.md)
**Blocked by:** —
**Assignee:** —
**Status:** open
**เปิดเมื่อ:** 2026-11-30 (จาก grilling ตั๋ว 02)

## ที่มา

`/file-dedup` (`internal_match.py` `deduplicate_files`) ยังมีตัวกรอง ML แบบเดิม (`conf > 0.6 → continue` ~บรรทัด 598) ซึ่งตั๋ว 02 ตัดสินไม่แตะตาม ADR 0002: ผู้เรียกเดียวคือ Edge Function `product-deduplication` ที่ไม่อยู่ใน `supabase/config.toml` และฝัง `http://127.0.0.1:8000` ซึ่งใน Edge Runtime ชี้กลับตัวมันเอง จึงน่าจะใช้งานไม่ได้อยู่แล้ว ไม่มีหน้าไหนในแอปเรียก

กติกา API ใน `AGENTS.md`: "ทุก endpoint ต้องมีผู้เรียกในแอป หรือมีบรรทัดในเอกสารว่ามีไว้ให้สคริปต์ใช้ ไม่งั้นลบ"

## คำถาม

1. ลบทั้ง route + Edge Function + ส่วนใน `docs/api/api-reference.md` + `types/fastapi.types.ts` (gen:types) หรือ
2. เก็บไว้ แต่แก้ให้ไม่ซ่อนคู่แบบเดียวกับตั๋ว 02 และเขียนในเอกสารว่าใครใช้
