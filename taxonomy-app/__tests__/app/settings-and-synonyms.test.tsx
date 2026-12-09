/**
 * สองหน้านี้เขียน/อ่านตารางที่ RLS ปิดไว้สำหรับ anon key
 * - /settings: `system_settings` ตอบ 406 ตอนโหลด และบันทึกไม่ลงเลย
 * - SynonymsPanel: `synonym_lemmas` / `synonym_terms` เขียนไม่ได้
 * ทั้งคู่ต้องผ่าน API route ที่ใช้ service role
 */
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

jest.mock('@/components/Layout/Sidebar', () => ({ __esModule: true, default: () => null }))
jest.mock('@/components/Layout/Header', () => ({ __esModule: true, default: () => null }))
jest.mock('react-hot-toast', () => ({ toast: { error: jest.fn(), success: jest.fn() } }))

jest.mock('@/utils/supabase', () => ({
  DatabaseService: {
    getRegexRules: jest.fn(async () => []),
    getKeywordRules: jest.fn(async () => []),
    getSynonyms: jest.fn(async () => [
      {
        id: 'syn-existing',
        code: 'SYN-EX',
        name_th: 'สแตนเลส',
        description: '',
        category_id: 'l1-1',
        is_active: true,
        terms: [
          { id: 't-1', term: 'สแตนเลส', is_primary: true, confidence_score: 1, source: 'manual', language: 'th', is_verified: true }
        ]
      }
    ]),
    getTaxonomyTree: jest.fn(async () => [
      {
        id: 'l0-1',
        name_th: 'เครื่องครัว',
        children: [{ id: 'l1-1', name_th: 'ช้อนส้อม', children: [] }]
      }
    ])
  }
}))

import { toast } from 'react-hot-toast'
import SettingsPage from '@/app/settings/page'
import SynonymsPanel from '@/components/Taxonomy/SynonymsPanel'

let fetchMock: jest.Mock

beforeEach(() => {
  ;(toast.error as jest.Mock).mockClear()
  fetchMock = jest.fn(async () => ({
    ok: true,
    status: 200,
    json: async () => ({ success: true, data: { id: 'row-1' } })
  }))
  global.fetch = fetchMock as unknown as typeof fetch
})

const requestsTo = (fragment: string) =>
  fetchMock.mock.calls.filter(call => String(call[0]).includes(fragment))

describe('หน้าตั้งค่า', () => {
  it('อ่านค่าตั้งค่าผ่าน API route ไม่ใช่คุยกับ Supabase ตรงด้วย anon key', async () => {
    render(<SettingsPage />)

    await waitFor(() => expect(requestsTo('/api/settings').length).toBeGreaterThan(0))
  })

  it('บอกให้ไปปลดล็อกเมื่อ route ตอบ 401 แทนที่จะโชว์ค่าเริ่มต้นเงียบๆ', async () => {
    // เส้นทางนี้อ่านผ่าน service role ข้าม RLS จึงถูก middleware กั้นไว้ด้วย
    fetchMock = jest.fn(async () => ({
      ok: false,
      status: 401,
      json: async () => ({ success: false, error: 'Unauthorized' })
    }))
    global.fetch = fetchMock as unknown as typeof fetch

    render(<SettingsPage />)

    await waitFor(() => expect(toast.error).toHaveBeenCalled())
    expect(String((toast.error as jest.Mock).mock.calls[0][0])).toContain('ปลดล็อก')
  })
})

describe('แผงคำพ้อง', () => {
  it('สร้าง synonym พร้อมคำพ้องผ่าน API route เดียว', async () => {
    render(<SynonymsPanel />)

    fireEvent.click(await screen.findByTestId('add-synonym-btn'))
    fireEvent.change(screen.getByPlaceholderText('e.g. สมาร์ทโฟน'), { target: { value: 'ปากกา' } })
    fireEvent.click(screen.getByTestId('add-term-btn'))
    fireEvent.change(screen.getAllByPlaceholderText('Term Variation')[0], {
      target: { value: 'ปากกาลูกลื่น' }
    })
    fireEvent.click(screen.getByTestId('save-synonym-btn'))

    await waitFor(() => expect(requestsTo('/api/synonyms').length).toBeGreaterThan(0))
    const [, init] = requestsTo('/api/synonyms')[0]
    const body = JSON.parse(String((init as RequestInit).body))
    expect(body.terms[0].term).toBe('ปากกาลูกลื่น')
  })

  it('แสดงหมวด L1 ใน dropdown และส่ง terms เมื่อแก้ไข synonym (PUT)', async () => {
    render(<SynonymsPanel />)

    const editBtn = await screen.findByTestId('edit-synonym-syn-existing')
    fireEvent.click(editBtn)
    expect(screen.getByTestId('category-select')).toHaveTextContent('เครื่องครัว › ช้อนส้อม')
    fireEvent.click(screen.getByTestId('add-term-btn'))
    const termInputs = screen.getAllByPlaceholderText('Term Variation')
    fireEvent.change(termInputs[1], { target: { value: 'เลส' } })
    fireEvent.click(screen.getByTestId('save-synonym-btn'))

    await waitFor(() => expect(requestsTo('/api/synonyms/syn-existing').length).toBeGreaterThan(0))
    const [, init] = requestsTo('/api/synonyms/syn-existing')[0]
    const body = JSON.parse(String((init as RequestInit).body))
    expect(body.terms).toHaveLength(2)
    expect(body.terms[1].term).toBe('เลส')
  })
})
