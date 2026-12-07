# ADR 0005: ใช้รหัสผ่านสำนักงานร่วมกันผ่าน `/unlock` แทนการสร้างระบบบัญชีผู้ใช้ (Supabase Auth)

- **Status:** accepted
- **Date:** 2026-12-07

## Context

ระบบนี้ใช้งานภายในร้านและผ่าน Cloudflare Tunnel โดยมี `auth.users` เป็น `0` แถว และในฐานข้อมูลมี RLS policies เดิม 42 ข้อที่อ้าง `auth.role()` / `auth.uid()` ซึ่งไม่มีทางเป็นจริงได้ การสร้างระบบผู้ใช้รายบุคคล (Supabase Auth) ต้องแก้ทุก API route และเปลี่ยนเวิร์กโฟลว์ของพนักงานทั้งระบบ

## Decision

เราตัดสินใจคงโมเดลความปลอดภัยด้วย **รหัสผ่านสำนักงานกลางรหัสเดียวผ่าน `/unlock`** (`sha256(INTERNAL_API_SECRET)` โดยบังคับความยาวอย่างน้อย 16 ตัวอักษรและไม่รับ fallback secret) ให้ Edge Middleware (`taxonomy-app/middleware.ts`) กั้นทุก `/api/*` (ทั้ง `GET` และ non-`GET` ยกเว้น `/api/unlock` และ `/api/lock`) พร้อมตั้ง cookie `secure` อัตโนมัติบน HTTPS และให้ทุก write API เรียกผ่าน `supabaseAdmin` (service role) แทนการสร้าง Supabase Auth

## Consequences

- `auth.users` ยังคงเป็น `0` แถว และ RLS policies 42 ข้อที่อ้าง `auth.role()` / `auth.uid()` เป็นเพียงการตั้งค่าเดิมที่ไม่ได้ใช้เป็นชั้นป้องกันจริง (ไม่ควรถือว่า RLS ป้องกันข้อมูลแทน `middleware.ts`)
- การหมุนหรือเปลี่ยน `INTERNAL_API_SECRET` จะทำให้ทุกเครื่องในร้านหลุด session พร้อมกัน และต้องกรอกรหัส `/unlock` ใหม่ (ไม่สามารถเพิกถอนสิทธิ์รายคนได้)
- หากในอนาคตต้องการบันทึกชื่อผู้ตรวจรายคนใน `review_history` หรือสิทธิ์ต่างระดับ ต้องรื้อทุก API route จาก `supabaseAdmin` ไปใช้ user session ของ Supabase Auth
