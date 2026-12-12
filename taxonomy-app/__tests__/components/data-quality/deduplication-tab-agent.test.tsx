/**
 * Tests AI Agent Judge verdict badges, summary counts, queue filter tabs,
 * and Step 4 Thai reasoning display in DeduplicationTab.tsx.
 */
import { render, screen, fireEvent, within } from '@testing-library/react'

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

const makePair = (
  id_a: string,
  id_b: string,
  name_a: string,
  name_b: string,
  similarity: number,
  agent_verdict: string | null,
  agent_confidence: number | null,
  agent_reason: string | null
) => ({
  id_a,
  id_b,
  name_a,
  name_b,
  sku_a: `SKU-${id_a}`,
  sku_b: `SKU-${id_b}`,
  category_a: 'ของใช้ในบ้าน',
  category_b: 'ของใช้ในบ้าน',
  category_id_a: 'cat-1',
  category_id_b: 'cat-1',
  similarity,
  ml_prediction: 'different',
  confidence: 0.85,
  reason: `ความคล้ายเวกเตอร์ ${(similarity * 100).toFixed(1)}% | ML ประเมิน: อาจแตกต่าง`,
  agent_verdict,
  agent_confidence,
  agent_reason
})

const mockScanResult = {
  total_scanned: 3028,
  candidates_found: 250,
  skipped_resolved: 0,
  ml_different_count: 3,
  agent_duplicate_count: 1,
  agent_different_count: 1,
  agent_uncertain_count: 1,
  pairs_found: 3,
  results: [
    makePair('a', 'b', 'แป้งแคร์สีชมพู', 'แป้งแคร์ชมพู', 0.99, 'duplicate', 0.97, 'สินค้าเดียวกัน ต่างแค่คำว่า สี'),
    makePair('c', 'd', 'สบู่อิงอร สูตรส้ม', 'สบู่อิงอร สูตรมะขาม', 0.98, 'different', 0.99, 'คนละสูตรชัดเจน (ส้ม vs มะขาม)'),
    makePair('e', 'f', 'ขันปั๊ม 12 ซม.', 'ขันปั๊ม 12 ซม. บาง', 0.95, 'uncertain', 0.74, 'ฝั่งหนึ่งระบุ บาง ส่วนอีกฝั่งไม่ระบุ')
  ],
  processing_time: 1.2,
  fallback_active: false,
  system_warnings: []
}

beforeEach(() => {
  global.fetch = jest.fn(async (url: string) => ({
    ok: true,
    status: 200,
    json: async () =>
      url.includes('/status/')
        ? { task_id: 't-agent', status: 'completed', progress: 100, message: '', result: mockScanResult, error: null }
        : { task_id: 't-agent', status: 'pending', message: '' }
  })) as unknown as typeof fetch
})

const runScan = async () => {
  render(<DeduplicationTab />)
  fireEvent.click(screen.getByRole('button', { name: /เริ่มการสแกนหาของซ้ำเชิงลึก/ }))
  await screen.findByText(/รายงานการสแกนคลังสินค้า/, undefined, { timeout: 5000 })
}

test('shows AI Agent summary counts and verdict reasons in preview table', async () => {
  await runScan()

  const statusBox = screen.getByRole('status')
  expect(statusBox).toHaveTextContent(/AI ผู้ตรวจคัดกรองแล้ว/)
  expect(statusBox).toHaveTextContent(/ยืนยันซ้ำ 1 คู่/)
  expect(statusBox).toHaveTextContent(/ก้ำกึ่งต้องให้คนดู 1 คู่/)
  expect(statusBox).toHaveTextContent(/คนละสินค้า 1 คู่/)

  // ตาราง (จอกว้าง) กับการ์ด (จอแคบ) อยู่ใน DOM ทั้งคู่ CSS เป็นตัวเลือกว่าจะโชว์อันไหน
  // จึงตรวจว่าเหตุผลของ Agent ครบทั้งสองที่
  const views = [screen.getByRole('table'), screen.getByRole('list', { name: 'คู่ซ้ำจากการตรวจของระบบ' })]
  for (const view of views) {
    expect(within(view).getByText('สินค้าเดียวกัน ต่างแค่คำว่า สี')).toBeInTheDocument()
    expect(within(view).getByText('คนละสูตรชัดเจน (ส้ม vs มะขาม)')).toBeInTheDocument()
    expect(within(view).getByText('ฝั่งหนึ่งระบุ บาง ส่วนอีกฝั่งไม่ระบุ')).toBeInTheDocument()
  }
})

test('filter buttons narrow preview rows and audit queue to actionable pairs', async () => {
  await runScan()

  // Default shows all 3 rows
  expect(screen.getAllByRole('row')).toHaveLength(4) // 1 header + 3 data

  // Filter to actionable (duplicate + uncertain = 2 pairs)
  fireEvent.click(screen.getByRole('button', { name: /เฉพาะคู่ที่ต้องดู/ }))
  expect(screen.getAllByRole('row')).toHaveLength(3) // 1 header + 2 data
  expect(screen.queryByText('สบู่อิงอร สูตรส้ม')).not.toBeInTheDocument()

  // Proceed to Step 4 Audit with filtered 2 pairs
  fireEvent.click(screen.getByRole('button', { name: /เริ่มตรวจทีละคู่/ }))
  expect(await screen.findByText(/1 \/ 2 คู่/)).toBeInTheDocument()
  expect(screen.getByText(/AI ผู้ตรวจว่า:/)).toBeInTheDocument()
  expect(screen.getByText('สินค้าเดียวกัน ต่างแค่คำว่า สี')).toBeInTheDocument()
})
