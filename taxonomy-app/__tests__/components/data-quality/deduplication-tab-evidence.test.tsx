/**
 * ตั๋ว 01 (Package 3): หน้าตรวจซ้ำในคลัง (DeduplicationTab Step 4) ต้องแสดงหลักฐาน
 * ราคาขาย / ต้นทุน / บาร์โค้ด / คำเตือนของทั้งฝั่ง A และฝั่ง B
 * และเปิด confirmation modal เตือนก่อนกดยุบรวมเมื่อบาร์โค้ดหรือราคาขายต่างกัน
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

jest.setTimeout(15000)

const conflictScanResult = {
  total_scanned: 100,
  candidates_found: 1,
  skipped_resolved: 0,
  ml_different_count: 0,
  pairs_found: 1,
  results: [
    {
      id_a: '11111111-1111-4111-8111-111111111111',
      id_b: '22222222-2222-4222-8222-222222222222',
      name_a: 'นมสด 200 มล.',
      name_b: 'นมสด 200 มล. แพ็ค',
      sku_a: 'SKU-A',
      sku_b: 'SKU-B',
      category_a: 'เครื่องดื่ม',
      category_b: 'เครื่องดื่ม',
      category_id_a: 'c1',
      category_id_b: 'c1',
      price_a: 25,
      price_b: 90,
      cost_a: 30,
      cost_b: 70,
      barcode_a: '8850001111111',
      barcode_b: '8850002222222',
      warnings_a: ['cost_exceeds_price'],
      warnings_b: [],
      similarity: 0.96,
      ml_prediction: 'similar',
      confidence: 0.9,
      reason: 'ML ประเมิน: อาจซ้ำกัน',
      agent_verdict: 'duplicate' as const,
      agent_reason: 'ชื่อใกล้เคียงกัน'
    }
  ],
  processing_time: 1,
  fallback_active: false,
  system_warnings: []
}

let fetchMock: jest.Mock

beforeEach(() => {
  fetchMock = jest.fn(async (url: string) => {
    if (url.includes('/status/')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({ task_id: 't', status: 'completed', progress: 100, message: '', result: conflictScanResult, error: null })
      }
    }
    if (url === '/api/similarity/resolve') {
      return {
        ok: true,
        status: 200,
        json: async () => ({ success: true })
      }
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ task_id: 't', status: 'pending', message: '' })
    }
  })
  global.fetch = fetchMock as unknown as typeof fetch
})

const goToAuditStep4 = async () => {
  render(<DeduplicationTab />)
  fireEvent.click(screen.getByRole('button', { name: /เริ่มการสแกนหาของซ้ำเชิงลึก/ }))
  await screen.findByText(/รายงานการสแกนคลังสินค้า/, undefined, { timeout: 5000 })
  fireEvent.click(screen.getByRole('button', { name: /เริ่มตรวจทีละคู่/ }))
  await screen.findByText(/1 \/ 1 คู่/)
}

const resolveCalls = () =>
  fetchMock.mock.calls.filter(([url]) => url === '/api/similarity/resolve')

test('แสดงราคาขาย ต้นทุน บาร์โค้ด และคำเตือนบนการ์ดฝั่ง A และ B', async () => {
  await goToAuditStep4()

  expect(screen.getByText('25 ฿')).toBeInTheDocument()
  expect(screen.getByText('30 ฿')).toBeInTheDocument()
  expect(screen.getByText('90 ฿')).toBeInTheDocument()
  expect(screen.getByText('70 ฿')).toBeInTheDocument()
  expect(screen.getByText('8850001111111')).toBeInTheDocument()
  expect(screen.getByText('8850002222222')).toBeInTheDocument()
  expect(screen.getByText('ต้นทุนสูงกว่าราคาขาย')).toBeInTheDocument()
  expect(screen.getByTestId('merge-conflict-banner')).toBeInTheDocument()
})

test('เปิด modal เตือนก่อนยุบรวมเมื่อบาร์โค้ดหรือราคาต่าง และยกเลิกได้โดยไม่ยิง API', async () => {
  await goToAuditStep4()

  fireEvent.click(screen.getByRole('button', { name: /ยุบรวมโดยเก็บฝั่งซ้าย สินค้า A/ }))

  expect(await screen.findByTestId('merge-confirm-modal')).toBeInTheDocument()
  expect(resolveCalls()).toHaveLength(0)

  fireEvent.click(screen.getByRole('button', { name: 'ยกเลิก' }))
  expect(screen.queryByTestId('merge-confirm-modal')).not.toBeInTheDocument()
  expect(resolveCalls()).toHaveLength(0)
})

test('กดปุ่มลัด A เปิด modal เตือน และกดยืนยันยุบรวมแล้วส่งคำขอ POST /api/similarity/resolve', async () => {
  await goToAuditStep4()

  fireEvent.keyDown(window, { key: 'a', code: 'KeyA' })
  expect(await screen.findByTestId('merge-confirm-modal')).toBeInTheDocument()
  expect(resolveCalls()).toHaveLength(0)

  fireEvent.click(screen.getByTestId('confirm-merge-anyway'))

  await waitFor(() => expect(resolveCalls()).toHaveLength(1))
  expect(JSON.parse(String(resolveCalls()[0][1].body))).toMatchObject({
    action: 'merge',
    keep_id: '11111111-1111-4111-8111-111111111111'
  })
})
