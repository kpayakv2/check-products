/**
 * Tests for POST /api/similarity/resolve
 *
 * @jest-environment node
 */
import { NextRequest } from 'next/server'

type DbCall = {
  table: string
  op: string
  payload?: any
  filters?: Record<string, any>
}

let calls: DbCall[] = []
let existingMatch: any = null
let keptProductRow: any = null
let productUpdateResult: { data: any[]; error: any } = { data: [{ id: '22222222-2222-2222-2222-222222222222' }], error: null }
let matchUpdateResult = { data: null, error: null as any }
let matchInsertResult = { data: null, error: null as any }

jest.mock('@/utils/supabase-admin', () => ({
  supabaseAdmin: {
    from: (table: string) => {
      let currentOp = ''
      let currentPayload: any = undefined
      let currentFilters: Record<string, any> = {}

      const chain: any = {
        select: (_cols?: string) => {
          currentOp = currentOp || 'select'
          return chain
        },
        update: (payload: any) => {
          currentOp = 'update'
          currentPayload = payload
          return chain
        },
        insert: (payload: any) => {
          currentOp = 'insert'
          currentPayload = payload
          calls.push({ table, op: 'insert', payload, filters: currentFilters })
          return Promise.resolve(matchInsertResult)
        },
        eq: (col: string, val: any) => {
          currentFilters[col] = val
          return chain
        },
        or: (condition: string) => {
          currentFilters['or'] = condition
          return chain
        },
        limit: async (n: number) => {
          calls.push({ table, op: 'select', filters: { ...currentFilters, limit: n } })
          if (table === 'products') {
            return { data: keptProductRow ? [keptProductRow] : [], error: null }
          }
          return { data: existingMatch ? [existingMatch] : [], error: null }
        },
        then: (resolve: (val: any) => any) => {
          calls.push({ table, op: currentOp, payload: currentPayload, filters: currentFilters })
          if (table === 'products' && currentOp === 'update') {
            return Promise.resolve(productUpdateResult).then(resolve)
          }
          if (table === 'similarity_matches' && currentOp === 'update') {
            return Promise.resolve(matchUpdateResult).then(resolve)
          }
          return Promise.resolve({ data: null, error: null }).then(resolve)
        }
      }
      return chain
    }
  }
}))

jest.mock('@/utils/rate-limit', () => ({
  rateLimit: () => ({ check: async () => undefined })
}))

import { POST } from '@/app/api/similarity/resolve/route'

const post = (body: Record<string, unknown>) =>
  POST(
    new NextRequest('http://127.0.0.1:3000/api/similarity/resolve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    })
  )

beforeEach(() => {
  calls = []
  existingMatch = null
  keptProductRow = null
  productUpdateResult = { data: [{ id: '22222222-2222-2222-2222-222222222222' }], error: null }
  matchUpdateResult = { data: null, error: null }
  matchInsertResult = { data: null, error: null }
})

describe('POST /api/similarity/resolve', () => {
  const idA = '11111111-1111-1111-1111-111111111111'
  const idB = '22222222-2222-2222-2222-222222222222'

  it('merge สำเร็จเมื่อไม่มีแถวเดิม: สร้างแถวใหม่โดยเรียง ID และมาร์กสถานะ duplicate ใน products', async () => {
    const res = await post({
      action: 'merge',
      id_a: idB, // ส่ง B ก่อน A เพื่อทดสอบการเรียง
      id_b: idA,
      keep_id: idA,
      similarity: 0.95
    })
    const body = await res.json()

    expect(res.status).toBe(200)
    expect(body.success).toBe(true)
    expect(body.message).toContain('successfully merged')

    // ตรวจสอบการ soft delete สินค้าที่ไม่ถูก keep
    const prodUpdate = calls.find((c) => c.table === 'products' && c.op === 'update')
    expect(prodUpdate).toBeDefined()
    expect(prodUpdate?.payload).toEqual({ status: 'duplicate' })
    expect(prodUpdate?.filters?.id).toBe(idB)

    // ตรวจสอบการ insert แถวใหม่
    const matchInsert = calls.find((c) => c.table === 'similarity_matches' && c.op === 'insert')
    expect(matchInsert).toBeDefined()
    expect(matchInsert?.payload?.product_a_id).toBe(idA) // เรียงน้อยไปมาก
    expect(matchInsert?.payload?.product_b_id).toBe(idB)
    expect(matchInsert?.payload?.match_type).toBe('semantic')
    expect(matchInsert?.payload?.algorithm).toBe('cosine')
    expect(matchInsert?.payload?.is_duplicate).toBe(true)
    expect(matchInsert?.payload?.reviewed).toBe(true)
    expect(matchInsert?.payload?.metadata?.resolved_action).toBe('merge')
    expect(matchInsert?.payload?.metadata?.keep_product_id).toBe(idA)
    expect(matchInsert?.payload?.metadata?.removed_product_id).toBe(idB)
  })

  it('merge สำเร็จเมื่อพบแถวเดิม (A, B): อัปเดตแถวเดิม ไม่ทับ match_type / algorithm / similarity_score', async () => {
    existingMatch = {
      id: 'match-row-111',
      product_a_id: idA,
      product_b_id: idB,
      similarity_score: 0.82,
      match_type: 'mined_legacy',
      algorithm: 'legacy_embedding_scan',
      is_duplicate: null,
      reviewed: false,
      metadata: { scan_batch: 'batch-01' }
    }

    const res = await post({
      action: 'merge',
      id_a: idA,
      id_b: idB,
      keep_id: idA,
      similarity: 0.95
    })
    const body = await res.json()

    expect(res.status).toBe(200)
    expect(body.success).toBe(true)

    // ต้องไม่มีการ insert แถวใหม่
    const matchInsert = calls.find((c) => c.table === 'similarity_matches' && c.op === 'insert')
    expect(matchInsert).toBeUndefined()

    // ต้องมี update แถวเดิม
    const matchUpdate = calls.find((c) => c.table === 'similarity_matches' && c.op === 'update')
    expect(matchUpdate).toBeDefined()
    expect(matchUpdate?.filters?.id).toBe('match-row-111')
    expect(matchUpdate?.payload?.is_duplicate).toBe(true)
    expect(matchUpdate?.payload?.reviewed).toBe(true)

    // ไม่แตะฟิลด์เดิม
    expect(matchUpdate?.payload?.match_type).toBeUndefined()
    expect(matchUpdate?.payload?.algorithm).toBeUndefined()
    expect(matchUpdate?.payload?.similarity_score).toBeUndefined()

    // เก็บ live score และ preserve metadata เดิม
    expect(matchUpdate?.payload?.metadata?.scan_batch).toBe('batch-01')
    expect(matchUpdate?.payload?.metadata?.resolved_action).toBe('merge')
    expect(matchUpdate?.payload?.metadata?.live_similarity_score).toBe(0.95)
  })

  it('merge สำเร็จเมื่อพบแถวเดิมทิศกลับด้าน (B, A): อัปเดตแถวเดิมตาม ID เดิม ไม่สลับ product_a_id/b_id', async () => {
    existingMatch = {
      id: 'match-row-reversed',
      product_a_id: idB, // เดิมเก็บ B เป็น A และ A เป็น B
      product_b_id: idA,
      similarity_score: 0.78,
      match_type: 'import_wizard_dedup',
      algorithm: 'legacy_embedding_scan',
      is_duplicate: null,
      reviewed: false,
      metadata: { imported_side: 'a' }
    }

    const res = await post({
      action: 'merge',
      id_a: idA,
      id_b: idB,
      keep_id: idB,
      similarity: 0.88
    })
    const body = await res.json()

    expect(res.status).toBe(200)
    expect(body.success).toBe(true)

    // ตรวจสอบการ select แบบสมมาตร
    const matchSelect = calls.find((c) => c.table === 'similarity_matches' && c.op === 'select')
    expect(matchSelect?.filters?.or).toContain(`and(product_a_id.eq.${idA},product_b_id.eq.${idB})`)
    expect(matchSelect?.filters?.or).toContain(`and(product_a_id.eq.${idB},product_b_id.eq.${idA})`)

    // อัปเดตที่ id ของแถวเดิม
    const matchUpdate = calls.find((c) => c.table === 'similarity_matches' && c.op === 'update')
    expect(matchUpdate?.filters?.id).toBe('match-row-reversed')
    expect(matchUpdate?.payload?.metadata?.imported_side).toBe('a')
    expect(matchUpdate?.payload?.metadata?.keep_product_id).toBe(idB)
    expect(matchUpdate?.payload?.metadata?.removed_product_id).toBe(idA)
  })

  it('keep_both สำเร็จ: บันทึก is_duplicate=false และไม่อัปเดต products', async () => {
    const res = await post({
      action: 'keep_both',
      id_a: idA,
      id_b: idB,
      similarity: 0.85
    })
    const body = await res.json()

    expect(res.status).toBe(200)
    expect(body.success).toBe(true)
    expect(body.message).toContain('Decided to keep both')

    // ไม่แตะตาราง products
    const prodUpdate = calls.find((c) => c.table === 'products' && c.op === 'update')
    expect(prodUpdate).toBeUndefined()

    // บันทึกใน similarity_matches
    const matchInsert = calls.find((c) => c.table === 'similarity_matches' && c.op === 'insert')
    expect(matchInsert?.payload?.is_duplicate).toBe(false)
    expect(matchInsert?.payload?.reviewed).toBe(true)
    expect(matchInsert?.payload?.metadata?.resolved_action).toBe('keep_both')
  })

  it('ตัดสินคู่เดิมซ้ำ (repeat decision): เก็บประวัติคำตัดสินก่อนหน้าไว้ใน metadata.history', async () => {
    existingMatch = {
      id: 'match-repeat',
      product_a_id: idA,
      product_b_id: idB,
      similarity_score: 0.88,
      match_type: 'semantic',
      algorithm: 'cosine',
      is_duplicate: false,
      reviewed: true,
      reviewed_at: '2026-09-01T12:00:00.000Z',
      metadata: {
        resolved_action: 'keep_both',
        resolved_at: '2026-09-01T12:00:00.000Z'
      }
    }

    const res = await post({
      action: 'merge',
      id_a: idA,
      id_b: idB,
      keep_id: idA,
      similarity: 0.88
    })
    const body = await res.json()

    expect(res.status).toBe(200)
    expect(body.success).toBe(true)

    const matchUpdate = calls.find((c) => c.table === 'similarity_matches' && c.op === 'update')
    expect(matchUpdate?.filters?.id).toBe('match-repeat')
    expect(matchUpdate?.payload?.is_duplicate).toBe(true)
    expect(matchUpdate?.payload?.metadata?.resolved_action).toBe('merge')

    // ตรวจสอบประวัติเดิม
    const history = matchUpdate?.payload?.metadata?.history
    expect(Array.isArray(history)).toBe(true)
    expect(history).toHaveLength(1)
    expect(history[0]).toMatchObject({
      action: 'keep_both',
      is_duplicate: false,
      reviewed_at: '2026-09-01T12:00:00.000Z'
    })
  })

  it('บันทึก ml_prediction และ confidence จากหน้าจอลงใน metadata (คำเดาของเครื่อง ณ ตอนตัดสิน)', async () => {
    const res = await post({
      action: 'keep_both',
      id_a: idA,
      id_b: idB,
      similarity: 0.91,
      ml_prediction: 'duplicate',
      confidence: 0.87
    })
    const body = await res.json()

    expect(res.status).toBe(200)
    expect(body.success).toBe(true)

    const matchInsert = calls.find((c) => c.table === 'similarity_matches' && c.op === 'insert')
    expect(matchInsert?.payload?.metadata?.ml_prediction).toBe('duplicate')
    expect(matchInsert?.payload?.metadata?.ml_confidence).toBe(0.87)
  })

  it('merge ล้มเหลวเมื่อไม่ระบุ keep_id: คืน 400', async () => {
    const res = await post({
      action: 'merge',
      id_a: idA,
      id_b: idB,
      similarity: 0.95
    })
    const body = await res.json()

    expect(res.status).toBe(400)
    expect(body.success).toBe(false)
    expect(body.error).toContain('keep_id is required')
  })

  it('merge ล้มเหลวเมื่อไม่พบสินค้าที่ต้องการลบ: คืน 404', async () => {
    productUpdateResult = { data: [], error: null }

    const res = await post({
      action: 'merge',
      id_a: idA,
      id_b: idB,
      keep_id: idA,
      similarity: 0.95
    })
    const body = await res.json()

    expect(res.status).toBe(404)
    expect(body.success).toBe(false)
    expect(body.error).toContain('ไม่พบสินค้าที่ต้องการลบ')
  })

  it('reject request เมื่อ input ไม่ถูกต้อง (invalid UUID หรือ invalid action)', async () => {
    const res1 = await post({
      action: 'merge',
      id_a: 'not-a-uuid',
      id_b: idB,
      keep_id: idA
    })
    expect(res1.status).toBe(400)

    const res2 = await post({
      action: 'unknown_action',
      id_a: idA,
      id_b: idB
    })
    expect(res2.status).toBe(400)
  })

  it('merge โอนบาร์โค้ดฝั่งที่ถูกยุบ (barcode + alt_barcodes) ไปเก็บใน kept.metadata.alt_barcodes โดยไม่ทับ barcode หลัก', async () => {
    productUpdateResult = {
      data: [{ id: idB, barcode: '42429357', metadata: { alt_barcodes: ['8850000000999', '8850000000111'] } }],
      error: null
    }
    keptProductRow = {
      id: idA,
      barcode: '8850000000111',
      metadata: { source: 'legacy_labelled', alt_barcodes: ['8850000000888'] }
    }

    const res = await post({
      action: 'merge',
      id_a: idA,
      id_b: idB,
      keep_id: idA,
      similarity: 0.96
    })
    expect(res.status).toBe(200)

    const prodUpdates = calls.filter((c) => c.table === 'products' && c.op === 'update')
    expect(prodUpdates).toHaveLength(2)
    expect(prodUpdates[0]?.filters?.id).toBe(idB)
    expect(prodUpdates[1]?.filters?.id).toBe(idA)
    expect(prodUpdates[1]?.payload?.barcode).toBeUndefined()
    expect(prodUpdates[1]?.payload?.metadata).toEqual({
      source: 'legacy_labelled',
      alt_barcodes: ['8850000000888', '42429357', '8850000000999']
    })

    const matchInsert = calls.find((c) => c.table === 'similarity_matches' && c.op === 'insert')
    expect(matchInsert?.payload?.metadata?.transferred_barcodes).toEqual(['42429357', '8850000000999'])
  })

  it('merge เมื่อ kept product ยังไม่มี barcode หลัก: โปรโมต barcode แรกของฝั่งที่ถูกยุบเป็นหลักและที่เหลือเป็น alt_barcodes', async () => {
    productUpdateResult = {
      data: [{ id: idB, barcode: '8851111111111', metadata: { alt_barcodes: ['42429357'] } }],
      error: null
    }
    keptProductRow = {
      id: idA,
      barcode: null,
      metadata: { source: 'legacy_labelled' }
    }

    const res = await post({
      action: 'merge',
      id_a: idA,
      id_b: idB,
      keep_id: idA,
      similarity: 0.95
    })
    expect(res.status).toBe(200)

    const prodUpdates = calls.filter((c) => c.table === 'products' && c.op === 'update')
    expect(prodUpdates).toHaveLength(2)
    expect(prodUpdates[1]?.filters?.id).toBe(idA)
    expect(prodUpdates[1]?.payload?.barcode).toBe('8851111111111')
    expect(prodUpdates[1]?.payload?.metadata).toEqual({
      source: 'legacy_labelled',
      alt_barcodes: ['42429357']
    })
  })
})
