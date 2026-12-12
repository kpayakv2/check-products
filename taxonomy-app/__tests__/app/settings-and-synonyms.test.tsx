/**
 * - /settings: ปุ่มที่ดูเหมือนกดได้ต้องทำงานจริง ไม่งั้นต้องไม่มี
 * - SynonymsPanel: `synonym_lemmas` / `synonym_terms` ที่ RLS ปิดไว้สำหรับ anon key
 *   ต้องเขียนผ่าน API route ที่ใช้ service role
 */
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'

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

describe('หน้าตั้งค่า — ไม่มีแท็บค่าระบบ', () => {
  // แท็บ "ค่าระบบ" บันทึกลง system_settings ได้จริง แต่ไม่มีโค้ดส่วนไหนอ่านค่ากลับไปใช้เลย
  // (ทั้ง FastAPI สคริปต์ route อื่น และ Edge Function) โมเดลจริงมาจาก EMBEDDING_MODEL_PATH
  // จึงเอาออกทั้งแท็บพร้อม /api/settings
  it('ไม่มีแท็บค่าระบบ และไม่เรียก /api/settings', async () => {
    render(<SettingsPage />)

    await screen.findByRole('tab', { name: /กฎคำสำคัญ/ })
    expect(screen.queryByRole('tab', { name: /ค่าระบบ/ })).not.toBeInTheDocument()
    expect(screen.queryByLabelText(/โมเดลที่ใช้/)).not.toBeInTheDocument()
    expect(requestsTo('/api/settings')).toHaveLength(0)
  })

  it('ไม่มี route /api/settings ค้างอยู่โดยไม่มีคนเรียก', () => {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const fs = require('fs') as typeof import('fs')
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const path = require('path') as typeof import('path')
    expect(fs.existsSync(path.join(__dirname, '..', '..', 'app', 'api', 'settings', 'route.ts'))).toBe(false)
  })
})

/**
 * ปุ่มที่เคยกดแล้วไม่เกิดอะไร: แก้ไข/ลบกฎ, Add Identifier/Keywords, JSON Setup และนำเข้าไฟล์
 * (สองอย่างหลังขึ้นว่าสำเร็จแต่แค่เปลี่ยนที่เห็นบนจอ รีเฟรชแล้วหาย)
 */
describe('หน้าตั้งค่า — ไม่มีปุ่มหลอก', () => {
  const keywordRule = {
    id: 'kw-1',
    name: 'กฎขัน',
    description: 'ตรวจจับภาชนะใส่น้ำ',
    keywords: ['ขัน'],
    category_id: 'l1-1',
    match_type: 'contains',
    priority: 1,
    confidence_score: 0.8,
    is_active: true
  }
  const regexRule = {
    id: 'rx-1',
    name: 'ขนาดลิตร',
    description: '',
    pattern: '\\d+\\s*ลิตร',
    flags: 'i',
    category_id: null,
    priority: 1,
    is_active: true
  }

  const openTab = async (name: RegExp) => {
    fireEvent.click(await screen.findByRole('tab', { name }))
  }

  beforeEach(() => {
    const db = jest.requireMock('@/utils/supabase').DatabaseService
    db.getKeywordRules.mockResolvedValue([keywordRule])
    db.getRegexRules.mockResolvedValue([regexRule])
  })

  afterEach(() => {
    const db = jest.requireMock('@/utils/supabase').DatabaseService
    db.getKeywordRules.mockResolvedValue([])
    db.getRegexRules.mockResolvedValue([])
  })

  it('ลบกฎ Keyword ผ่าน API route แล้วเอาการ์ดออกหลังลบสำเร็จ', async () => {
    render(<SettingsPage />)
    await openTab(/กฎคำสำคัญ/)

    fireEvent.click(await screen.findByRole('button', { name: 'ลบกฎคำสำคัญ กฎขัน' }))
    fireEvent.click(await screen.findByTestId('confirm-dialog-accept'))

    await waitFor(() => expect(screen.queryByText('กฎขัน')).not.toBeInTheDocument())
    const calls = requestsTo('/api/keyword-rules/kw-1')
    expect(calls).toHaveLength(1)
    expect(calls[0][1]).toMatchObject({ method: 'DELETE' })
  })

  it('ลบไม่สำเร็จแล้วกฎยังอยู่บนจอ พร้อมบอกเหตุผล', async () => {
    fetchMock.mockImplementation(async (url: string) =>
      String(url).includes('/api/keyword-rules/')
        ? { ok: false, status: 404, json: async () => ({ success: false, error: 'ไม่พบกฎที่ต้องการลบ' }) }
        : { ok: true, status: 200, json: async () => ({ success: true, data: {} }) }
    )
    render(<SettingsPage />)
    await openTab(/กฎคำสำคัญ/)

    fireEvent.click(await screen.findByRole('button', { name: 'ลบกฎคำสำคัญ กฎขัน' }))
    fireEvent.click(await screen.findByTestId('confirm-dialog-accept'))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('ไม่พบกฎที่ต้องการลบ'))
    expect(screen.getByText('กฎขัน')).toBeInTheDocument()
  })

  it('กดยกเลิกในกล่องยืนยันแล้วไม่ลบ', async () => {
    render(<SettingsPage />)
    await openTab(/กฎคำสำคัญ/)

    fireEvent.click(await screen.findByRole('button', { name: 'ลบกฎคำสำคัญ กฎขัน' }))
    const dialog = await screen.findByRole('dialog', { name: /ลบกฎ/ })
    expect(dialog).toHaveTextContent('กฎขัน')
    fireEvent.click(within(dialog).getByRole('button', { name: 'ยกเลิก' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(requestsTo('/api/keyword-rules/')).toHaveLength(0)
    expect(screen.getByText('กฎขัน')).toBeInTheDocument()
  })

  it('ไม่มีปุ่มแก้ไขหรือเพิ่มกฎ Keyword ที่ยังไม่มีของจริงรองรับ', async () => {
    render(<SettingsPage />)
    await openTab(/กฎคำสำคัญ/)
    await screen.findByText('กฎขัน')

    expect(screen.queryByRole('button', { name: /แก้ไขกฎ/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Add Keywords/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /JSON Setup/i })).not.toBeInTheDocument()
  })

  it('กฎ Regex ดูได้อย่างเดียว และบอกว่ายังไม่ได้ใช้ตอนจัดหมวด', async () => {
    render(<SettingsPage />)
    await screen.findByText('ขนาดลิตร')

    expect(screen.getByText(/ยังไม่ได้ใช้ตอนจัดหมวดสินค้า/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /กฎ Regex/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Add Identifier/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /JSON Setup/i })).not.toBeInTheDocument()
  })

  it('แท็บส่งออกมีแค่ส่งออก ไม่มีนำเข้าที่เขียนทับแค่บนจอ', async () => {
    render(<SettingsPage />)
    await openTab(/ส่งออก/)

    expect(screen.getByRole('button', { name: /ดาวน์โหลดไฟล์กฎ/ })).toBeInTheDocument()
    expect(screen.queryByLabelText(/นำเข้า/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Upload Rule Archive/i)).not.toBeInTheDocument()
  })
})

describe('แผงคำพ้อง', () => {
  it('สร้าง synonym พร้อมคำพ้องผ่าน API route เดียว', async () => {
    render(<SynonymsPanel />)

    fireEvent.click(await screen.findByTestId('add-synonym-btn'))
    fireEvent.change(screen.getByPlaceholderText('เช่น สมาร์ทโฟน'), { target: { value: 'ปากกา' } })
    fireEvent.click(screen.getByTestId('add-term-btn'))
    fireEvent.change(screen.getAllByPlaceholderText('คำที่ใช้เรียก')[0], {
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
    const termInputs = screen.getAllByPlaceholderText('คำที่ใช้เรียก')
    fireEvent.change(termInputs[1], { target: { value: 'เลส' } })
    fireEvent.click(screen.getByTestId('save-synonym-btn'))

    await waitFor(() => expect(requestsTo('/api/synonyms/syn-existing').length).toBeGreaterThan(0))
    const [, init] = requestsTo('/api/synonyms/syn-existing')[0]
    const body = JSON.parse(String((init as RequestInit).body))
    expect(body.terms).toHaveLength(2)
    expect(body.terms[1].term).toBe('เลส')
  })

  it('ลบคำพ้องหลังกดยืนยันในกล่องของแอป', async () => {
    render(<SynonymsPanel />)

    fireEvent.click(await screen.findByTestId('delete-synonym-syn-existing'))
    const dialog = await screen.findByRole('dialog', { name: /ลบคำพ้อง/ })
    expect(dialog).toHaveTextContent('สแตนเลส')
    fireEvent.click(within(dialog).getByTestId('confirm-dialog-accept'))

    await waitFor(() => expect(requestsTo('/api/synonyms/syn-existing').length).toBe(1))
    expect(requestsTo('/api/synonyms/syn-existing')[0][1]).toMatchObject({ method: 'DELETE' })
  })
})
