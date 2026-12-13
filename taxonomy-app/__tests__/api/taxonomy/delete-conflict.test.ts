/**
 * DELETE /api/taxonomy/[id] เมื่อหมวดยังมีของผูกอยู่
 *
 * FK จริงบน taxonomy_nodes (ตรวจ 2026-12-12): หมวดย่อย / keyword_rules /
 * product_category_suggestions ลบตาม (CASCADE) แต่ `products.category_id`,
 * `regex_rules.category_id` และ `review_history.{old,new}_category_id` เป็น NO ACTION
 * — Postgres จึงปฏิเสธทั้งคำสั่งด้วย 23503 ถ้ายังมีแถวพวกนี้ชี้มาที่หมวดนั้น
 * หรือที่หมวดย่อยตัวไหนก็ได้ที่จะถูก cascade ลบไปด้วย
 *
 * เดิม route ตอบ 500 "Database constraint violation" ซึ่งคนในออฟฟิศทำอะไรต่อไม่ได้
 * เทสต์นี้ล็อกว่าต้องตอบ 409 พร้อมข้อความไทยที่บอกจำนวนและสิ่งที่ต้องทำ
 *
 * @jest-environment node
 */
import { NextRequest } from 'next/server'

type Call = { table: string; op: string; filters: Array<[string, unknown]>; range?: [number, number] }

const calls: Call[] = []
let results: Record<string, { data?: unknown; error?: unknown; count?: number | null }> = {}

/** PostgREST คืนไม่เกิน max_rows (1000) ต่อคำขอ ไม่ว่าจะขอ range หรือไม่ — จำลองเพดานนั้นด้วย */
const MAX_ROWS = 1000

const resultFor = (call: Call) => {
  const result = results[`${call.table}.${call.op}`] ?? { data: null, error: null, count: null }
  if (!Array.isArray(result.data)) return result
  const [from, to] = call.range ?? [0, MAX_ROWS - 1]
  return { ...result, data: result.data.slice(from, Math.min(to + 1, from + MAX_ROWS)) }
}

const makeChain = (table: string, op: string) => {
  const call: Call = { table, op, filters: [] }
  calls.push(call)
  const chain: any = {
    select: () => chain,
    eq: (column: string, value: unknown) => {
      call.filters.push([`eq:${column}`, value])
      return chain
    },
    in: (column: string, value: unknown) => {
      call.filters.push([`in:${column}`, value])
      return chain
    },
    or: (expr: string) => {
      call.filters.push(['or', expr])
      return chain
    },
    order: () => chain,
    range: (from: number, to: number) => {
      call.range = [from, to]
      return chain
    },
    then: (resolve: (v: unknown) => unknown, reject?: (e: unknown) => unknown) =>
      Promise.resolve(resultFor(call)).then(resolve, reject)
  }
  return chain
}

jest.mock('@/utils/supabase-admin', () => ({
  supabaseAdmin: {
    from: (table: string) => ({
      select: () => makeChain(table, 'select'),
      delete: () => makeChain(table, 'delete')
    })
  }
}))

import { DELETE } from '@/app/api/taxonomy/[id]/route'

const ROOT = '11111111-1111-1111-1111-111111111111'
const CHILD = '22222222-2222-2222-2222-222222222222'
const GRANDCHILD = '33333333-3333-3333-3333-333333333333'
const OTHER = '44444444-4444-4444-4444-444444444444'

/** ข้อผิดพลาดที่ PostgREST ส่งกลับจริงเมื่อ products ยังชี้มาที่หมวดย่อย */
const fkError = (table: string) => ({
  code: '23503',
  message: `update or delete on table "taxonomy_nodes" violates foreign key constraint "${table}_category_id_fkey" on table "${table}"`,
  details: `Key (id)=(${CHILD}) is still referenced from table "${table}".`,
  hint: null
})

const del = (id: string) =>
  DELETE(new NextRequest(`http://127.0.0.1:3000/api/taxonomy/${id}`, { method: 'DELETE' }), {
    params: { id }
  })

beforeEach(() => {
  calls.length = 0
  results = {
    'taxonomy_nodes.select': {
      data: [
        { id: ROOT, parent_id: null },
        { id: CHILD, parent_id: ROOT },
        { id: GRANDCHILD, parent_id: CHILD },
        { id: OTHER, parent_id: null }
      ],
      error: null
    },
    'products.select': { data: null, error: null, count: 0 },
    'regex_rules.select': { data: null, error: null, count: 0 },
    'review_history.select': { data: null, error: null, count: 0 }
  }
})

describe('DELETE /api/taxonomy/[id] — หมวดที่ยังมีของผูกอยู่', () => {
  it('ตอบ 409 พร้อมจำนวนสินค้ารวมหมวดย่อย แทน 500', async () => {
    results['taxonomy_nodes.delete'] = { data: null, error: fkError('products') }
    results['products.select'] = { data: null, error: null, count: 7 }

    const res = await del(ROOT)
    const body = await res.json()

    expect(res.status).toBe(409)
    expect(body.success).toBe(false)
    expect(body.error).toBe('หมวดนี้ยังมีสินค้า 7 รายการ (รวมหมวดย่อย) ย้ายสินค้าออกก่อนจึงจะลบได้')
  })

  it('นับสินค้าทั้งต้นไม้ย่อย (ตัวเอง + ลูก + หลาน) ไม่ใช่เฉพาะหมวดที่กดลบ', async () => {
    results['taxonomy_nodes.delete'] = { data: null, error: fkError('products') }
    results['products.select'] = { data: null, error: null, count: 3 }

    await del(ROOT)

    const productCount = calls.find(c => c.table === 'products' && c.op === 'select')
    expect(productCount).toBeDefined()
    const [, ids] = productCount!.filters.find(([k]) => k === 'in:category_id')!
    expect(new Set(ids as string[])).toEqual(new Set([ROOT, CHILD, GRANDCHILD]))
  })

  it('ไล่หมวดย่อยครบแม้ taxonomy_nodes เกินหนึ่งหน้า (max_rows 1000)', async () => {
    // หมวดอื่น 1,200 แถวมาก่อน หลานของ ROOT อยู่หน้าที่สอง — ถ้าดึงหน้าเดียวจะหล่นหาย
    const filler = Array.from({ length: 1200 }, (_, i) => ({
      id: `f${String(i).padStart(7, '0')}-0000-0000-0000-000000000000`,
      parent_id: null
    }))
    results['taxonomy_nodes.select'] = {
      data: [
        { id: ROOT, parent_id: null },
        { id: CHILD, parent_id: ROOT },
        ...filler,
        { id: GRANDCHILD, parent_id: CHILD }
      ],
      error: null
    }
    results['taxonomy_nodes.delete'] = { data: null, error: fkError('products') }
    results['products.select'] = { data: null, error: null, count: 1 }

    await del(ROOT)

    const productCount = calls.find(c => c.table === 'products' && c.op === 'select')!
    const [, ids] = productCount.filters.find(([k]) => k === 'in:category_id')!
    expect(new Set(ids as string[])).toEqual(new Set([ROOT, CHILD, GRANDCHILD]))
    expect(calls.filter(c => c.table === 'taxonomy_nodes' && c.op === 'select').length).toBeGreaterThan(1)
  })

  it('ตอบ 409 พร้อมข้อความเมื่อ regex_rules ยังผูกกับหมวดอยู่', async () => {
    results['taxonomy_nodes.delete'] = { data: null, error: fkError('regex_rules') }
    results['regex_rules.select'] = { data: null, error: null, count: 2 }

    const res = await del(ROOT)
    const body = await res.json()

    expect(res.status).toBe(409)
    expect(body.success).toBe(false)
    expect(body.error).toContain('กฎ regex 2 ข้อ')
  })

  it('ตอบ 409 พร้อมข้อความเมื่อ review_history ยังอ้างถึงหมวดอยู่', async () => {
    results['taxonomy_nodes.delete'] = { data: null, error: fkError('review_history') }
    results['review_history.select'] = { data: null, error: null, count: 4 }

    const res = await del(ROOT)
    const body = await res.json()

    expect(res.status).toBe(409)
    expect(body.success).toBe(false)
    expect(body.error).toContain('ประวัติการตรวจสินค้า 4 รายการ')
  })

  it('ยังตอบ 409 ด้วยข้อความกลาง ๆ ถ้านับไม่ได้ ไม่ตกไปเป็น 500', async () => {
    results['taxonomy_nodes.delete'] = { data: null, error: fkError('products') }
    results['products.select'] = { data: null, error: { code: '57014', message: 'timeout' }, count: null }

    const res = await del(ROOT)
    const body = await res.json()

    expect(res.status).toBe(409)
    expect(body.success).toBe(false)
    expect(body.error).toContain('ลบหมวดนี้ไม่ได้')
  })

  it('ตอบ 200 เมื่อลบได้จริง และไม่ต้องนับอะไรเลย', async () => {
    results['taxonomy_nodes.delete'] = { data: [{ id: ROOT }], error: null }

    const res = await del(ROOT)
    const body = await res.json()

    expect(res.status).toBe(200)
    expect(body.success).toBe(true)
    expect(calls.some(c => c.table === 'products')).toBe(false)
  })
})
