/**
 * แท็บ "รอการอนุมัติ" ของหน้า /import ตายไปแล้ว — มันอ่านจาก
 * `suggestion_method = 'hybrid_ai_preview'` ซึ่งมีที่เขียนอยู่ที่เดียวคือ
 * /api/import/process ที่ไม่มี UI เรียกแล้ว (เป็นของ ProcessingStep ที่ถูกลบไป)
 * ในฐานข้อมูลจริงจึงมี 0 แถวตลอดกาล
 */
import { render, screen, waitFor, fireEvent } from '@testing-library/react'

jest.mock('@/components/Layout/Sidebar', () => ({ __esModule: true, default: () => null }))
jest.mock('@/components/Layout/Header', () => ({ __esModule: true, default: () => null }))
jest.mock('@/components/Import/WizardTab', () => ({
  __esModule: true,
  default: ({ initialMode }: { initialMode?: string }) => <div>wizard:{initialMode ?? 'upload'}</div>
}))
jest.mock('@/components/Import/ImportHistory', () => ({
  __esModule: true,
  default: () => <div>ตารางประวัติ</div>
}))

import ImportPage from '@/app/import/page'

const fetchMock = jest.fn(async () => ({ ok: true, json: async () => ({}) }))

beforeEach(() => {
  fetchMock.mockClear()
  global.fetch = fetchMock as unknown as typeof fetch
})

describe('หน้า /import', () => {
  it('ไม่มีแท็บรอการอนุมัติที่ตายแล้ว', async () => {
    render(<ImportPage />)

    expect(screen.queryByTestId('pending-reviews-card')).not.toBeInTheDocument()
    expect(screen.queryByText(/Pending Reviews/i)).not.toBeInTheDocument()
  })

  it('ไม่เรียก API ที่ถูกลบไปแล้ว', async () => {
    render(<ImportPage />)

    await waitFor(() => expect(screen.getByTestId('new-import-card')).toBeInTheDocument())
    const calledUrls = fetchMock.mock.calls.map(call => String((call as unknown[])[0]))
    expect(calledUrls.some(url => url.includes('/api/import/pending'))).toBe(false)
  })

  it('ยังมีประวัติการนำเข้าให้ดู', async () => {
    render(<ImportPage />)

    expect(await screen.findByText('ตารางประวัติ')).toBeInTheDocument()
  })

  it('การ์ดไฟล์ที่เคยอัปโหลดเปิด wizard ที่โหมดเลือกไฟล์เดิมเลย', async () => {
    render(<ImportPage />)

    fireEvent.click(screen.getByRole('button', { name: /ไฟล์ที่เคยอัปโหลด/ }))

    expect(await screen.findByText('wizard:storage')).toBeInTheDocument()
  })

  it('การ์ดนำเข้าไฟล์ใหม่เปิด wizard ที่โหมดอัปโหลด', async () => {
    render(<ImportPage />)

    fireEvent.click(screen.getByTestId('new-import-card'))

    expect(await screen.findByText('wizard:upload')).toBeInTheDocument()
  })

  it('ไม่มีการ์ดที่ไม่มีของจริงรองรับ (แม่แบบ CSV, นำเข้าแบบเร็ว)', () => {
    render(<ImportPage />)

    expect(screen.queryByText('แม่แบบไฟล์ CSV')).not.toBeInTheDocument()
    expect(screen.queryByText('นำเข้าแบบเร็ว')).not.toBeInTheDocument()
    expect(screen.queryByText(/ข้ามขั้นตอนรีวิว/)).not.toBeInTheDocument()
  })
})
