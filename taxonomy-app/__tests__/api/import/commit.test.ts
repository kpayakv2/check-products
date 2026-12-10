/**
 * route นี้ใช้ NextRequest ซึ่งต่อยอดจาก Request ของ Fetch API
 * jsdom ที่ตั้งไว้เป็นค่าเริ่มต้นไม่มี global พวกนี้ จึงต้องรันบน node
 *
 * @jest-environment node
 */
import { NextRequest } from 'next/server'

/**
 * ตัวแทน supabase client แบบบางที่สุดที่รองรับเฉพาะลูกโซ่ที่ route นี้เรียกใช้จริง
 * ผลลัพธ์ของแต่ละตาราง/แต่ละคำสั่งกำหนดจากภายนอกได้ และบันทึกไว้ว่าถูกเรียกอะไรบ้าง
 */
type Result = { data?: unknown; error?: unknown }

const calls: { table: string; op: string; payload?: unknown }[] = []
let results: Record<string, Result> = {}

const makeChain = (table: string, op: string, payload?: unknown) => {
  calls.push({ table, op, payload })
  const result = () => results[`${table}.${op}`] ?? { data: null, error: null }
  const chain: any = {
    select: () => chain,
    eq: () => chain,
    in: () => chain,
    maybeSingle: async () => result(),
    single: async () => result(),
    then: (resolve: (v: Result) => unknown) => Promise.resolve(result()).then(resolve)
  }
  return chain
}

jest.mock('@/utils/supabase-admin', () => ({
  supabaseAdmin: {
    from: (table: string) => ({
      select: (_cols?: string) => makeChain(table, 'select'),
      insert: (payload: unknown) => makeChain(table, 'insert', payload),
      update: (payload: unknown) => makeChain(table, 'update', payload),
      delete: () => makeChain(table, 'delete')
    })
  }
}))

jest.mock('@/utils/rate-limit', () => ({
  rateLimit: () => ({ check: async () => undefined })
}))

import { POST } from '@/app/api/import/commit/route'

const RUN_ID = 'run-1234567890'
const EXISTING_BATCH = '44444444-4444-4444-4444-444444444444'

const dedupBody = {
  action: 'dedup',
  wizard_run_id: RUN_ID,
  file_name: 'test.csv',
  items: [{ name_th: 'ปากกาลูกลื่น', cleaned_name: 'ปากกาลูกลื่น', bucket: 'new', similarity: 0 }]
}

const postDedup = () =>
  POST(new NextRequest('http://127.0.0.1:3000/api/import/commit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(dedupBody)
  }))

const importInserts = () => calls.filter((c) => c.table === 'imports' && c.op === 'insert')

describe('/api/import/commit — กันบันทึกซ้ำด้วย wizard_run_id', () => {
  beforeEach(() => {
    calls.length = 0
    results = {}
    // embedAll ยิงไปที่ FastAPI — ตอบให้สำเร็จไว้ ไม่ใช่ประเด็นของเทสต์ชุดนี้
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ embeddings: [[0.1, 0.2]] })
    }) as unknown as typeof fetch
  })

  it('รอบที่เคยบันทึกแล้ว คืนผลของ batch เดิมโดยไม่สร้างใหม่', async () => {
    results['imports.select'] = { data: { id: EXISTING_BATCH }, error: null }
    results['products.select'] = {
      data: [{ id: 'p1', name_th: 'ปากกาลูกลื่น', status: 'pending_review_category' }],
      error: null
    }

    const response = await postDedup()
    const payload = await (response as Response).json()

    expect(payload.success).toBe(true)
    expect(payload.reused).toBe(true)
    expect(payload.import_batch_id).toBe(EXISTING_BATCH)
    // คีย์ products ต้องมาครบ ขั้นจัดหมวดหมู่ใช้ทำ map ชื่อ → id
    expect(payload.products).toEqual([
      { id: 'p1', name_th: 'ปากกาลูกลื่น', status: 'pending_review_category' }
    ])
    expect(importInserts()).toHaveLength(0)
  })

  it('ไม่เคยบันทึก จะสร้าง batch ใหม่พร้อมแนบ wizard_run_id ตั้งแต่ตอน insert', async () => {
    results['imports.select'] = { data: null, error: null }
    results['imports.insert'] = { data: { id: 'batch-ใหม่' }, error: null }
    results['products.insert'] = {
      data: [{ id: 'p1', name_th: 'ปากกาลูกลื่น', status: 'pending_review_category' }],
      error: null
    }

    const response = await postDedup()
    const payload = await (response as Response).json()

    expect(payload.success).toBe(true)
    expect(payload.reused).toBeUndefined()

    // ต้องอยู่ใน insert ไม่ใช่ไปเติมทีหลัง ไม่งั้นช่วงขอ embedding จะเป็นช่องให้บันทึกซ้ำ
    const inserted = importInserts()[0].payload as { metadata?: { wizard_run_id?: string } }
    expect(inserted.metadata?.wizard_run_id).toBe(RUN_ID)
  })

  it('อัปเดตสถานะตอนจบต้องไม่ลบ wizard_run_id ทิ้ง', async () => {
    results['imports.select'] = { data: null, error: null }
    results['imports.insert'] = { data: { id: 'batch-ใหม่' }, error: null }
    results['products.insert'] = {
      data: [{ id: 'p1', name_th: 'ปากกาลูกลื่น', status: 'pending_review_category' }],
      error: null
    }

    await postDedup()

    const update = calls.find((c) => c.table === 'imports' && c.op === 'update')
    const metadata = (update?.payload as { metadata?: Record<string, unknown> })?.metadata
    expect(metadata?.wizard_run_id).toBe(RUN_ID)
    expect(metadata).toHaveProperty('counts')
  })

  it('สองคำขอชนกันจน unique index ตัดออก คืนผลของ batch ที่บันทึกสำเร็จแทนการโยน error', async () => {
    results['imports.select'] = { data: { id: EXISTING_BATCH }, error: null }
    results['imports.insert'] = { data: null, error: { code: '23505', message: 'duplicate key' } }
    results['products.select'] = {
      data: [{ id: 'p1', name_th: 'ปากกาลูกลื่น', status: 'pending_review_category' }],
      error: null
    }

    // ครั้งแรกต้องผ่านด่านเช็คก่อนไปได้ จึงให้ select คืน null รอบแรกแล้วค่อยเจอทีหลัง
    let firstLookup = true
    results['imports.select'] = { data: null, error: null }
    const original = results
    Object.defineProperty(original, 'imports.select', {
      get() {
        if (firstLookup) {
          firstLookup = false
          return { data: null, error: null }
        }
        return { data: { id: EXISTING_BATCH }, error: null }
      },
      configurable: true
    })

    const response = await postDedup()
    const payload = await (response as Response).json()

    expect(payload.success).toBe(true)
    expect(payload.reused).toBe(true)
    expect(payload.import_batch_id).toBe(EXISTING_BATCH)
  })

  it('ปฏิเสธคำขอที่ไม่มี wizard_run_id', async () => {
    const response = await POST(new NextRequest('http://127.0.0.1:3000/api/import/commit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...dedupBody, wizard_run_id: undefined })
    }))

    expect((response as Response).status).toBe(400)
    expect(importInserts()).toHaveLength(0)
  })
})

describe('/api/import/commit — คู่ที่บันทึกลง similarity_matches', () => {
  const STOCK_ID = '55555555-5555-4555-8555-555555555555'

  beforeEach(() => {
    calls.length = 0
    results = {}
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ embeddings: [[0.1, 0.2]] })
    }) as unknown as typeof fetch
    results['imports.select'] = { data: null, error: null }
    results['imports.insert'] = { data: { id: 'batch-ใหม่' }, error: null }
    results['products.select'] = { data: [{ id: STOCK_ID, name_th: 'ถังปูน 15 สี SP' }], error: null }
    results['products.insert'] = {
      data: [{ id: 'new-1', name_th: 'ถังปูน 15 สี sp', status: 'rejected' }],
      error: null
    }
  })

  const commitDuplicate = (extra: Record<string, unknown> = {}) =>
    POST(new NextRequest('http://127.0.0.1:3000/api/import/commit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'dedup',
        wizard_run_id: RUN_ID,
        items: [
          {
            name_th: 'ถังปูน 15 สี sp',
            bucket: 'duplicate',
            similarity: 0.985,
            matched_product_id: STOCK_ID,
            ...extra
          }
        ]
      })
    }))

  const savedPair = () =>
    calls.find((c) => c.table === 'similarity_matches' && c.op === 'insert')?.payload as
      Array<Record<string, unknown>> | undefined

  it('ไม่ประทับ reviewed ให้การทิ้งที่เครื่องตัดสินเอง', async () => {
    await commitDuplicate()

    const [pair] = savedPair() ?? []
    expect(pair).toBeDefined()
    // reviewed หมายถึงคนตัดสินแล้วเท่านั้น (CONTEXT.md) ส่วนคำตอบของเครื่องเก็บใน is_duplicate
    expect(pair.reviewed).toBe(false)
    expect(pair.reviewed_at).toBeNull()
    expect(pair.is_duplicate).toBe(true)
    expect(pair.match_type).toBe('import_duplicate')
  })

  it('ประทับ reviewed เมื่อคนเป็นผู้ตัดสินในขั้นรีวิวของ wizard', async () => {
    await commitDuplicate({ reviewed_by_user: true })

    const [pair] = savedPair() ?? []
    expect(pair.reviewed).toBe(true)
    expect(typeof pair.reviewed_at).toBe('string')
  })

  it('คนกดว่าไม่ซ้ำในขั้นรีวิว ต้องบันทึกคู่ไว้เป็นข้อมูลสอน ML ด้วย', async () => {
    await commitDuplicate({ bucket: 'new', reviewed_by_user: true })

    const [pair] = savedPair() ?? []
    expect(pair).toBeDefined()
    expect(pair.is_duplicate).toBe(false)
    expect(pair.reviewed).toBe(true)
    expect(pair.product_b_id).toBe(STOCK_ID)
    expect((pair.metadata as { labelled_by?: string }).labelled_by).toBe('wizard_review')
  })

  it('ของใหม่ที่ ML ตัดสินเอง บันทึกคู่ไว้ตามรอยได้ แต่ไม่นับเป็นคำตัดสินของคน', async () => {
    await commitDuplicate({ bucket: 'new', ml_auto_new: true })

    const [pair] = savedPair() ?? []
    expect(pair).toBeDefined()
    expect(pair.is_duplicate).toBe(false)
    expect(pair.reviewed).toBe(false)
    expect(pair.match_type).toBe('import_ml_new')
    expect((pair.metadata as { labelled_by?: string }).labelled_by).toBe('ml_auto')

    const products = calls.find((c) => c.table === 'products' && c.op === 'insert')?.payload as
      Array<{ metadata: { dedup_decided_by?: string } }>
    expect(products[0].metadata.dedup_decided_by).toBe('ml_auto')
  })

  it('ของใหม่ที่เครื่องตัดสินเองไม่ถูกบันทึกเป็นคู่ เพราะไม่มีคนยืนยัน', async () => {
    await commitDuplicate({ bucket: 'new' })

    expect(savedPair()).toBeUndefined()
  })

  it('บอกที่มาของการตัดสินไว้ใน metadata ให้แยกคนกับเครื่องย้อนหลังได้', async () => {
    await commitDuplicate()
    const machine = (savedPair() ?? [])[0].metadata as { labelled_by?: string }

    calls.length = 0
    results['imports.select'] = { data: null, error: null }
    await commitDuplicate({ reviewed_by_user: true })
    const human = (savedPair() ?? [])[0].metadata as { labelled_by?: string }

    expect(machine.labelled_by).toBe('machine_import')
    expect(human.labelled_by).toBe('wizard_review')
  })

  it('name_th คือชื่อเดิมในไฟล์ ชื่อที่ล้างแล้วอยู่ใน metadata.clean_name และใช้ทำ embedding', async () => {
    const original = 'ถังปูน 15 สี (SP) #12'
    const cleaned = 'ถังปูน 15 สี sp 12'
    results['imports.select'] = { data: null, error: null }
    results['imports.insert'] = { data: { id: 'batch-ใหม่' }, error: null }
    results['products.insert'] = { data: [{ id: 'new-1', name_th: original, status: 'pending_review_category' }], error: null }

    await POST(new NextRequest('http://127.0.0.1:3000/api/import/commit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'dedup',
        wizard_run_id: RUN_ID,
        items: [{ name_th: original, cleaned_name: cleaned, bucket: 'new', similarity: 0 }]
      })
    }))

    const rows = calls.find((c) => c.table === 'products' && c.op === 'insert')?.payload as Array<Record<string, any>>
    expect(rows[0].name_th).toBe(original)
    expect(rows[0].metadata.clean_name).toBe(cleaned)
    // embedding ของสินค้าอื่นในฐานข้อมูลทำจากชื่อที่ล้างแล้ว — ของใหม่ต้องทำแบบเดียวกัน
    const embedCall = (global.fetch as jest.Mock).mock.calls.find(([url]) => String(url).includes('/api/embed/batch'))
    expect(JSON.parse(embedCall[1].body).texts).toEqual([cleaned])
  })

  it('บันทึก sku, barcode, price, cost, unit_name ลงตาราง products', async () => {
    await commitDuplicate({
      sku: 'SKU-001',
      barcode: '8850001234567',
      price: 49.5,
      cost: 30,
      unit_name: 'ขวด'
    })

    const insertCall = calls.find((c) => c.table === 'products' && c.op === 'insert')
    const rows = insertCall?.payload as Array<Record<string, unknown>>
    expect(rows[0]).toMatchObject({
      sku: 'SKU-001',
      barcode: '8850001234567',
      price: 49.5,
      cost: 30,
      unit_name: 'ขวด'
    })
  })
})

describe('/api/import/commit — หมวดที่เครื่องอนุมัติเอง (มติเจ้าของ 2026-12-10)', () => {
  const PRODUCT = '66666666-6666-4666-8666-666666666666'
  const CATEGORY = '77777777-7777-4777-8777-777777777777'
  const BATCH = '88888888-8888-4888-8888-888888888888'

  beforeEach(() => {
    calls.length = 0
    results = {}
  })

  const categorize = (autoApproved: boolean, status = 'pending_review_category', updatedRows = [{ id: PRODUCT }]) => {
    results['products.select'] = { data: { metadata: { source: 'import_wizard' }, status }, error: null }
    results['products.update'] = { data: updatedRows, error: null }
    return POST(new NextRequest('http://127.0.0.1:3000/api/import/commit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'categorize',
        wizard_run_id: RUN_ID,
        import_batch_id: BATCH,
        assignments: [{ product_id: PRODUCT, category_id: CATEGORY, category_name: 'กาว',
                        confidence_score: 0.82, auto_approved: autoApproved }],
      }),
    }))
  }

  const productUpdate = () =>
    calls.find((c) => c.table === 'products' && c.op === 'update')?.payload as Record<string, any>

  it('เครื่องได้สิทธิ์ → อนุมัติทันทีและติดป้าย ml_auto ไม่ประทับเวลาตรวจของคน', async () => {
    const body = await (await categorize(true)).json()

    expect(productUpdate()).toMatchObject({ status: 'approved', category_id: CATEGORY })
    expect(productUpdate().metadata).toMatchObject({ source: 'import_wizard', category_decided_by: 'ml_auto' })
    expect(productUpdate().reviewed_at).toBeUndefined()
    expect(body).toMatchObject({ success: true, updated: 1, auto_approved: 1 })
  })

  it('ไม่ได้สิทธิ์ → ใส่หมวดแนะนำแล้วรอคนที่หน้า Verify เหมือนเดิม', async () => {
    const body = await (await categorize(false)).json()

    expect(productUpdate().status).toBeUndefined()
    expect(productUpdate().metadata.category_decided_by).toBeUndefined()
    expect(body).toMatchObject({ updated: 1, auto_approved: 0 })
  })

  it('สินค้าที่ยังรอตัดสินว่าซ้ำไหม ไม่อนุมัติหมวดเองแม้เครื่องได้สิทธิ์', async () => {
    await categorize(true, 'pending_review_dedup')

    expect(productUpdate().status).toBeUndefined()
    expect(productUpdate().metadata.category_decided_by).toBeUndefined()
  })

  it('แถวไม่ถูกแก้ (id ผิด) ไม่นับว่าบันทึกสำเร็จ', async () => {
    const body = await (await categorize(true, 'pending_review_category', [])).json()

    expect(body).toMatchObject({ updated: 0, auto_approved: 0 })
  })
})
