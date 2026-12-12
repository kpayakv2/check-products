/**
 * ตั๋ว 02: หน้าตรวจซ้ำเคยซ่อนคู่ที่ ML เดาว่าคนละชิ้น (มั่นใจ > 0.6) ก่อนถึงมือคน
 * สแกนที่ 0.90 เจอ 250 คู่ ซ่อน 216 — รวมของซ้ำที่คนยืนยันแล้ว เช่น `แป้งแคร์สีชมพู` ↔ `แป้งแคร์ชมพู`
 * และตัดที่เพดาน 100 คู่โดยไม่บอก
 *
 * ตัดสินแล้ว: ML ไม่ซ่อน แค่ติดป้าย · บอกบนจอว่าแสดงกี่คู่จากทั้งหมด และคัดอะไรออกไปเท่าไร
 */
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

jest.mock('framer-motion', () => ({
  motion: new Proxy({}, {
    get: () => ({ children, initial, animate, exit, transition, whileHover, whileTap, layout, ...props }: any) => (
      <div {...props}>{children}</div>
    )
  }),
  AnimatePresence: ({ children }: any) => <>{children}</>
}))

jest.mock('lucide-react', () => new Proxy({}, {
  get: (_t, prop) => (props: any) => <div data-testid={`mock-icon-${String(prop)}`} {...props} />
}))

jest.mock('react-hot-toast', () => ({ toast: { error: jest.fn(), success: jest.fn() } }))

import DeduplicationTab from '@/components/data-quality/DeduplicationTab'

const pair = (id_a: string, id_b: string, name_a: string, name_b: string, ml_prediction: string, similarity: number) => ({
  id_a, id_b, name_a, name_b, ml_prediction, similarity,
  sku_a: 'A', sku_b: 'B', category_a: 'หมวด', category_b: 'หมวด', category_id_a: 'c', category_id_b: 'c',
  confidence: 0.85, reason: `ML ประเมิน: ${ml_prediction === 'similar' ? 'อาจซ้ำกัน' : 'อาจแตกต่าง'} (มั่นใจ 85.0%)`
})

const scanResult = {
  total_scanned: 3028,
  candidates_found: 250,
  skipped_resolved: 40,
  ml_different_count: 1,
  pairs_found: 210,
  results: [
    pair('e', 'f', 'ถังปูนสีดำ', 'ถังปูน สีดำ', 'similar', 0.96),
    pair('a', 'b', 'แป้งแคร์สีชมพู', 'แป้งแคร์ชมพู', 'different', 0.99)
  ],
  processing_time: 1,
  fallback_active: false,
  system_warnings: []
}

let fetchMock: jest.Mock

// หน้าจอ poll สถานะทุก 2 วินาที — ใช้นาฬิกาจริง เพราะ interval ถูกตั้งหลัง fetch แรก resolve
jest.setTimeout(15000)

beforeEach(() => {
  fetchMock = jest.fn(async (url: string) => ({
    ok: true,
    status: 200,
    json: async () =>
      url.includes('/status/')
        ? { task_id: 't', status: 'completed', progress: 100, message: '', result: scanResult, error: null }
        : { task_id: 't', status: 'pending', message: '' }
  }))
  global.fetch = fetchMock as unknown as typeof fetch
})

const scanToPreview = async () => {
  render(<DeduplicationTab />)
  fireEvent.click(screen.getByRole('button', { name: /เริ่มการสแกนหาของซ้ำเชิงลึก/ }))
  await screen.findByText(/รายงานการสแกนคลังสินค้า/, undefined, { timeout: 5000 })
}

test('preview says how many pairs the limit held back', async () => {
  await scanToPreview()
  expect(screen.getByText(/แสดง 2 จาก 210 คู่/)).toBeInTheDocument()
})

test('preview counts the pairs already settled and the ones the ML doubts', async () => {
  await scanToPreview()
  expect(screen.getByText(/ถึงเกณฑ์ 250 คู่/)).toBeInTheDocument()
  expect(screen.getByText(/คนหรือกฎตัดสินแล้ว 40 คู่/)).toBeInTheDocument()
  expect(screen.getByText(/ML เดาว่าคนละชิ้น 1 คู่/)).toBeInTheDocument()
})

test('rescanning for the rest asks the backend for every pair it found', async () => {
  await scanToPreview()
  fireEvent.click(screen.getByRole('button', { name: /สแกนใหม่ให้ครบ 210 คู่/ }))
  await waitFor(() => {
    const scans = fetchMock.mock.calls.filter(([url, init]) => url.endsWith('/scan-internal') && init?.method === 'POST')
    expect(JSON.parse(scans[scans.length - 1][1].body).limit).toBe(210)
  })
})

test('the audit queue keeps the pair the ML calls different', async () => {
  await scanToPreview()
  fireEvent.click(screen.getByRole('button', { name: /เริ่มตรวจทีละคู่/ }))
  expect(await screen.findByText(/1 \/ 2 คู่/)).toBeInTheDocument()
})
