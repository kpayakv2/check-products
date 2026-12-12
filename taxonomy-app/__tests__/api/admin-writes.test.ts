/**
 * ทุกหน้าในแอปคุยกับ Supabase ด้วย anon key แต่ policy ของ taxonomy_nodes /
 * synonym_lemmas ให้เขียนได้เฉพาะ role taxonomy_editor|admin
 * ผลที่พิสูจน์กับ DB จริงแล้ว: insert ได้ 42501, update ได้ 200 พร้อม array ว่าง
 * (ไม่มี error) และ delete ได้ 204 ทั้งที่ไม่มีแถวไหนถูกลบ — หน้าเว็บจึงขึ้นว่า
 * "ลบเรียบร้อยแล้ว" โดยที่ข้อมูลยังอยู่
 *
 * เทสต์ชุดนี้ล็อกว่า route ที่รับงานเขียนต้องใช้ service role และต้องบอกได้ว่า
 * "ไม่พบแถวที่จะแก้/ลบ" แทนที่จะเงียบแล้วรายงานว่าสำเร็จ
 *
 * @jest-environment node
 */
import { NextRequest } from 'next/server'

type Filter = { kind: string; column?: string; value?: unknown }
type Call = { table: string; op: string; payload?: unknown; filters: Filter[] }

const calls: Call[] = []
/** ผลลัพธ์ต่อ `<table>.<op>` กำหนดจากในเทสต์ */
let results: Record<string, { data?: unknown; error?: unknown }> = {}

const resultFor = (table: string, op: string) =>
  results[`${table}.${op}`] ?? { data: null, error: null }

const makeChain = (table: string, op: string, payload?: unknown) => {
  const call: Call = { table, op, payload, filters: [] }
  calls.push(call)
  const chain: any = {
    select: () => chain,
    eq: (column: string, value: unknown) => {
      call.filters.push({ kind: 'eq', column, value })
      return chain
    },
    is: (column: string, value: unknown) => {
      call.filters.push({ kind: 'is', column, value })
      return chain
    },
    order: (column: string) => {
      call.filters.push({ kind: 'order', column })
      return chain
    },
    limit: () => chain,
    single: async () => resultFor(table, op),
    maybeSingle: async () => resultFor(table, op),
    then: (resolve: (v: unknown) => unknown) => Promise.resolve(resultFor(table, op)).then(resolve)
  }
  return chain
}

jest.mock('@/utils/supabase-admin', () => ({
  supabaseAdmin: {
    from: (table: string) => ({
      select: () => makeChain(table, 'select'),
      insert: (payload: unknown) => makeChain(table, 'insert', payload),
      update: (payload: unknown) => makeChain(table, 'update', payload),
      upsert: (payload: unknown) => makeChain(table, 'upsert', payload),
      delete: () => makeChain(table, 'delete')
    })
  }
}))

jest.mock('@/utils/rate-limit', () => ({
  rateLimit: () => ({ check: async () => undefined }),
  getClientIP: () => '127.0.0.1'
}))

import { POST as createTaxonomy } from '@/app/api/taxonomy/route'
import { PUT as updateTaxonomy, DELETE as deleteTaxonomy } from '@/app/api/taxonomy/[id]/route'
import { POST as createSynonym } from '@/app/api/synonyms/route'
import { PUT as updateSynonym, DELETE as deleteSynonym } from '@/app/api/synonyms/[id]/route'

const NODE_ID = '11111111-1111-1111-1111-111111111111'

const post = (url: string, body: unknown) =>
  new NextRequest(`http://127.0.0.1:3000${url}`, { method: 'POST', body: JSON.stringify(body) })

const put = (url: string, body: unknown) =>
  new NextRequest(`http://127.0.0.1:3000${url}`, { method: 'PUT', body: JSON.stringify(body) })

const callsTo = (table: string, op: string) => calls.filter(c => c.table === table && c.op === op)

beforeEach(() => {
  calls.length = 0
  results = {}
})

describe('POST /api/taxonomy', () => {
  it('สร้างหมวดหมู่ผ่าน service role ไม่ใช่ anon key ที่ RLS ปิดอยู่', async () => {
    results['taxonomy_nodes.insert'] = { data: { id: NODE_ID, name_th: 'เครื่องเขียน' }, error: null }

    const response = await createTaxonomy(post('/api/taxonomy', { name_th: 'เครื่องเขียน' }))

    expect(response.status).toBe(201)
    expect(callsTo('taxonomy_nodes', 'insert')).toHaveLength(1)
  })

  it('ไม่ส่ง parent_id เป็นสตริงว่างไปให้คอลัมน์ uuid', async () => {
    results['taxonomy_nodes.insert'] = { data: { id: NODE_ID }, error: null }

    await createTaxonomy(post('/api/taxonomy', { name_th: 'เครื่องเขียน', parent_id: '' }))

    const [insert] = callsTo('taxonomy_nodes', 'insert')
    expect((insert.payload as Record<string, unknown>).parent_id).toBeUndefined()
  })
})

describe('PUT /api/taxonomy/[id]', () => {
  it('บอกว่าไม่พบแถว แทนที่จะรายงานว่าแก้สำเร็จทั้งที่ไม่มีอะไรเปลี่ยน', async () => {
    results['taxonomy_nodes.update'] = { data: null, error: null }

    const response = await updateTaxonomy(put(`/api/taxonomy/${NODE_ID}`, { name_th: 'ใหม่' }), {
      params: { id: NODE_ID }
    })

    expect(response.status).toBe(404)
  })
})

describe('DELETE /api/taxonomy/[id]', () => {
  it('ตอบ 404 เมื่อไม่มีแถวไหนถูกลบจริง', async () => {
    results['taxonomy_nodes.delete'] = { data: [], error: null }

    const response = await deleteTaxonomy(
      new NextRequest(`http://127.0.0.1:3000/api/taxonomy/${NODE_ID}`, { method: 'DELETE' }),
      { params: { id: NODE_ID } }
    )

    expect(response.status).toBe(404)
  })

  it('ตอบสำเร็จเมื่อลบได้จริง', async () => {
    results['taxonomy_nodes.delete'] = { data: [{ id: NODE_ID }], error: null }

    const response = await deleteTaxonomy(
      new NextRequest(`http://127.0.0.1:3000/api/taxonomy/${NODE_ID}`, { method: 'DELETE' }),
      { params: { id: NODE_ID } }
    )

    expect(response.status).toBe(200)
  })
})

describe('POST /api/synonyms', () => {
  it('บันทึกคำพ้องที่ส่งมาด้วย ไม่ใช่ตรวจว่ามีแล้วทิ้ง', async () => {
    results['synonym_lemmas.insert'] = { data: { id: 'syn-1' }, error: null }
    results['synonym_terms.insert'] = { data: [{ id: 'term-1' }], error: null }

    const response = await createSynonym(
      post('/api/synonyms', {
        name: 'ปากกา',
        terms: [{ term: 'ปากกาลูกลื่น', is_primary: true }]
      })
    )

    expect(response.status).toBe(201)
    expect(callsTo('synonym_lemmas', 'insert')).toHaveLength(1)
    expect(callsTo('synonym_terms', 'insert')).toHaveLength(1)
  })
})

describe('PUT /api/synonyms/[id]', () => {
  it('อัปเดตทั้ง lemma และ terms ที่ส่งมา', async () => {
    results['synonym_lemmas.update'] = { data: { id: NODE_ID, name_th: 'สแตนเลส' }, error: null }
    results['synonym_terms.delete'] = { data: [], error: null }
    results['synonym_terms.insert'] = {
      data: [{ id: 't-1', term: 'เลส', is_verified: true }],
      error: null,
    }

    const response = await updateSynonym(
      put(`/api/synonyms/${NODE_ID}`, {
        name_th: 'สแตนเลส',
        terms: [{ term: 'เลส', is_primary: false, is_verified: true }],
      }),
      { params: { id: NODE_ID } }
    )
    const body = await response.json()

    expect(response.status).toBe(200)
    expect(body.success).toBe(true)
    expect(callsTo('synonym_lemmas', 'update')).toHaveLength(1)
    expect((callsTo('synonym_lemmas', 'update')[0].payload as Record<string, unknown>).terms).toBeUndefined()
    expect(callsTo('synonym_terms', 'delete')).toHaveLength(1)
    expect(callsTo('synonym_terms', 'insert')).toHaveLength(1)
  })

  it('ตอบ 400 เมื่อ body ไม่ถูกต้อง', async () => {
    const response = await updateSynonym(
      put(`/api/synonyms/${NODE_ID}`, { terms: [] }),
      { params: { id: NODE_ID } }
    )
    expect(response.status).toBe(400)
  })

  it('ตอบ 404 เมื่อไม่พบ synonym ที่ต้องการแก้ไขหรือลบ', async () => {
    results['synonym_lemmas.update'] = { data: null, error: null }
    const putResp = await updateSynonym(
      put(`/api/synonyms/${NODE_ID}`, { name_th: 'ใหม่' }),
      { params: { id: NODE_ID } }
    )
    expect(putResp.status).toBe(404)

    results['synonym_lemmas.delete'] = { data: [], error: null }
    const delResp = await deleteSynonym(
      new NextRequest(`http://127.0.0.1:3000/api/synonyms/${NODE_ID}`, { method: 'DELETE' }),
      { params: { id: NODE_ID } }
    )
    expect(delResp.status).toBe(404)
  })
})
