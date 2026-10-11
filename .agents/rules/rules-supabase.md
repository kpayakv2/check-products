---
name: rules-supabase
description: |
  กฎมาตรฐานสำหรับการทำงานกับ Supabase และฐานข้อมูล PostgreSQL
  ครอบคลุม Client Usage, Type Safety, RLS และ Vector Search
  ใช้เมื่อ: สร้างหรือแก้ไขตารางใน Supabase · เขียน Supabase Query หรือ RPC Function · เขียน API route ที่อ่าน/เขียน DB · งานที่เกี่ยวกับ pgvector หรือ Embedding · Migration หรือ Schema changes
trigger: model_decision
---

# ⚡ Supabase & Database Rules

> บ้านรายละเอียดของ [`AGENTS.md`](../../AGENTS.md) § Supabase / Database และ § API Contract — ถ้าไฟล์นี้ขัดกับ `AGENTS.md` ให้ถือ `AGENTS.md` เป็นหลัก แล้วแก้ไฟล์นี้ให้ตรง

## Context
ใช้เมื่อมีการสร้างหรือแก้ไขตารางฐานข้อมูล, เขียน Query ผ่าน Supabase Client, หรือเขียน API route ที่อ่าน/เขียน DB (Edge Functions ถูกลบทั้งหมดแล้ว 2026-10-11 — logic AI อยู่ใน FastAPI)

## Port Configuration (Windows Local Dev)
- **Supabase API Gateway:** พอร์ต `54331` (เนื่องจาก `54321` ถูก Windows Reserve)
- **Database Port:** พอร์ต `54325`
- **Connection:** ใช้ `127.0.0.1` แทน `localhost` ใน Python/FastAPI เสมอ (Win32 quirk)

## Standards
- **Client Usage**: ใช้ Supabase Client เสมอ ห้ามเขียน SQL Direct ใน Application Code
- **Type Safety**: client ทั้งสองตัว (`supabase`, `supabaseAdmin`) ผูก `<Database>` จาก `types/database.types.ts` ไว้แล้ว — type ของแถวมาจาก `@/types` เท่านั้น ห้ามเขียน interface ตารางเอง (`AGENTS.md` กฎเหล็กข้อ 8)
- **Row Level Security (RLS)**: ต้องเปิดใช้งาน RLS ในทุกตาราง — แต่ policy ที่อ้าง `auth.role()`/`auth.uid()` ไม่มีวันผ่านในโปรเจกต์นี้ (ไม่มีล็อกอิน) การเขียนต้องไปผ่าน route ที่ใช้ `supabaseAdmin` หลัง `middleware.ts` ไม่ใช่เพิ่ม policy — ดู `AGENTS.md` § Authentication
- **Vector Search**: ใช้ค่า Cosine Distance (`<=>`) เป็นหลักสำหรับงาน Similarity
- **Embedding Dimension**: **384 dims** (`paraphrase-multilingual-MiniLM-L12-v2`) เท่านั้น

## 🔭 Schema-Aware Development (Socraticode)

ก่อนเพิ่มหรือแก้ไข Column/Table ใหม่ ต้องทำขั้นตอนนี้:

1. **ตรวจสอบ schema artifacts ที่มีอยู่:**
   ```
   codebase_context { projectPath: "d:\\product_checker\\check-products" }
   ```
   → ดูว่า `DATABASE_SCHEMA.md` เป็นเวอร์ชันล่าสุดหรือยัง

2. **ค้นหาว่า Column/Table ที่จะเพิ่มมีการใช้ที่ไหนบ้าง:**
   ```
   codebase_search { query: "ชื่อตารางหรือ column ที่จะแก้" }
   ```

3. **วิเคราะห์ blast radius ของ migration:**
   ```
   codebase_impact { target: "ชื่อไฟล์ migration" }
   ```

## Examples


### ✅ Good: Query ที่ type มาจาก client `<Database>` + เขียนแล้วตรวจว่ากระทบแถวจริง
```typescript
import { supabaseAdmin } from '@/utils/supabase-admin'   // createClient<Database>
import type { ProductRow } from '@/types'

// data มี type เป็น Pick<ProductRow, 'id' | 'name_th'>[] อัตโนมัติ ไม่ต้องใส่ generic เอง
const { data, error } = await supabaseAdmin.from('products').select('id, name_th').eq('id', productId)

// UPDATE/DELETE ที่ไม่กระทบแถวไหน PostgREST ตอบ 200 [] — ต้อง .select('id') แล้วเช็กเอง (AGENTS.md § API Contract)
const { data: updated } = await supabaseAdmin.from('products').update({ status: 'approved' }).eq('id', productId).select('id')
if (!updated?.length) return NextResponse.json({ success: false, error: 'Not found' }, { status: 404 })
```

### ❌ Bad: เขียน type ตารางเอง / ใช้ generic แบบ supabase-js v1
```typescript
interface Product { id: string; name: string }      // ซ้ำกับ types/ และเน่าแยกจาก DB ได้
const { data } = await supabase.from<Product>('products').select()   // ไวยากรณ์ v1 + ไม่ตรวจแถวที่ได้
```

### ✅ Good: การทำ Semantic Search (SQL RPC) — 384 dim
```sql
-- สร้าง Function สำหรับคำนวณความคล้าย
CREATE OR REPLACE FUNCTION match_products (
  query_embedding vector(384),
  match_threshold float,
  match_count int
)
RETURNS TABLE (id uuid, name text, similarity float)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  SELECT id, name, 1 - (embedding <=> query_embedding) AS similarity
  FROM products
  WHERE 1 - (embedding <=> query_embedding) > match_threshold
  ORDER BY embedding <=> query_embedding
  LIMIT match_count;
END;
$$;
```

### ❌ Bad: การดึงข้อมูล Vector ทั้งหมดมาคำนวณใน Application
```typescript
// สิ้นเปลือง Memory และ Bandwidth อย่างมาก
const { data: all_vectors } = await supabase.from('products').select('embedding');
// แล้วมาวน loop คำนวณใน JS (ห้ามทำเด็ดขาด)
```
