/**
 * สแกนที่ไม่เจอคู่ต้องไม่ขึ้นกล่อง "ระบบ AI ไม่พร้อมใช้งาน" (รอบสิบสาม, 13 ธ.ค. 2026)
 *
 * บั๊กอยู่ฝั่ง backend: `/scan-internal` เคยตอบ `fallback_active=true` ทุกครั้งที่ไม่มีคู่ให้ ML ประเมิน
 * แม้โมเดลพร้อม (ดู tests/unit/test_scan_fallback_flag_only_when_model_unusable.py)
 * เทสต์นี้ล็อกสัญญาฝั่งหน้า: กล่องเตือนขึ้นตาม `fallback_active` เท่านั้น ไม่ใช่ตามว่ามีคู่หรือไม่
 */
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { toast } from 'react-hot-toast'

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

const emptyScan = (fallback_active: boolean, system_warnings: string[] = []) => ({
  total_scanned: 3058,
  candidates_found: 0,
  skipped_resolved: 0,
  ml_different_count: 0,
  agent_duplicate_count: 0,
  agent_different_count: 0,
  agent_uncertain_count: 0,
  pairs_found: 0,
  results: [],
  processing_time: 1,
  fallback_active,
  system_warnings
})

// หน้าจอ poll สถานะทุก 2 วินาที — ใช้นาฬิกาจริง เพราะ interval ถูกตั้งหลัง fetch แรก resolve
jest.setTimeout(15000)

const mockScan = (result: ReturnType<typeof emptyScan>) => {
  global.fetch = jest.fn(async (url: string) => ({
    ok: true,
    status: 200,
    json: async () =>
      url.includes('/status/')
        ? { task_id: 't', status: 'completed', progress: 100, message: '', result, error: null }
        : { task_id: 't', status: 'pending', message: '' }
  })) as unknown as typeof fetch
}

const startScan = () => {
  render(<DeduplicationTab />)
  fireEvent.click(screen.getByRole('button', { name: /เริ่มการสแกนหาของซ้ำเชิงลึก/ }))
}

beforeEach(() => jest.clearAllMocks())

test('โมเดลพร้อมแต่สแกนไม่เจอคู่ → บอกว่าไม่พบของซ้ำ ไม่ขึ้นกล่องระบบ AI ไม่พร้อม', async () => {
  mockScan(emptyScan(false))
  startScan()

  await waitFor(() => expect(toast.success).toHaveBeenCalledWith(expect.stringMatching(/ไม่พบสินค้าซ้ำ/)), {
    timeout: 5000
  })
  expect(screen.queryByRole('dialog', { name: /ระบบ AI ไม่พร้อมใช้งาน/ })).not.toBeInTheDocument()
})

test('โมเดลใช้ไม่ได้จริง → ยังขึ้นกล่องพร้อมเหตุผล แม้ไม่มีคู่', async () => {
  mockScan(emptyScan(true, ['โหลดไฟล์โมเดลไม่ขึ้น (EOFError) ต้องเทรนใหม่']))
  startScan()

  const dialog = await screen.findByRole('dialog', { name: /ระบบ AI ไม่พร้อมใช้งาน/ }, { timeout: 5000 })
  expect(dialog).toHaveTextContent('โหลดไฟล์โมเดลไม่ขึ้น (EOFError) ต้องเทรนใหม่')
})
