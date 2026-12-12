import { render, screen, fireEvent, waitFor, act } from '@testing-library/react'
import WizardTab from '@/components/Import/WizardTab'
import type { WizardItem } from '@/types/import'

jest.mock('framer-motion', () => ({
  motion: {
    div: ({ children, ...props }: any) => <div {...props}>{children}</div>,
    p: ({ children, ...props }: any) => <p {...props}>{children}</p>
  },
  AnimatePresence: ({ children }: any) => <>{children}</>
}))

jest.mock('lucide-react', () => new Proxy({}, {
  get: (_t, prop) => (props: any) => <div data-testid={`mock-icon-${String(prop)}`} {...props} />
}))

jest.mock('@/components/Layout/Sidebar', () => () => null)
jest.mock('@/components/Layout/Header', () => () => null)
jest.mock('@/components/Import/StorageImport', () => () => null)

const mockCleaned: WizardItem[] = [{ _cleaned_name: 'ปากกาลูกลื่น', price: 15 }]
const defaultDeduped: WizardItem[] = [{ _cleaned_name: 'ปากกาลูกลื่น', price: 15, _bucket: 'new', _source: 'backend' }]
let mockDeduped: WizardItem[] = defaultDeduped
const defaultCategorized: WizardItem[] = [{
  _cleaned_name: 'ปากกาลูกลื่น',
  _bucket: 'new',
  _source: 'backend',
  _suggested_category: 'เครื่องเขียน',
  _suggested_category_id: '33333333-3333-3333-3333-333333333333',
  _confidence: 0.9
}]
let mockCategorized: WizardItem[] = defaultCategorized

// แทนแต่ละขั้นด้วยปุ่มเดียวที่ยิง onComplete — เทสต์นี้สนใจการประสานงานของ WizardTab
// ไม่ใช่ UI ภายในของแต่ละขั้น ซึ่งมีเทสต์ของตัวเองแยกอยู่แล้ว
//
// ตัวแปรที่ขึ้นต้นด้วย mock อ้างใน factory ได้ (jest อนุญาตไว้) และค่าถูกอ่านตอนคลิก
// ไม่ใช่ตอนสร้าง factory จึงพ้นช่วง TDZ ไปแล้วเสมอ
jest.mock('@/components/Import/UploadAndMappingStep', () => ({ onComplete, importMode }: any) => (
  <button
    data-import-mode={importMode}
    onClick={() => onComplete({ product_name: 'name' }, { headers: ['name'], rows: [{ name: 'ปากกาลูกลื่น' }] })}
  >
    stub-upload
  </button>
))
jest.mock('@/components/Import/DataCleaningStep', () => ({ onComplete }: any) => (
  <button onClick={() => onComplete(mockCleaned)}>stub-clean</button>
))
jest.mock('@/components/Import/DeduplicationStep', () => ({ onComplete }: any) => (
  <button onClick={() => onComplete(mockDeduped)}>stub-dedup</button>
))
jest.mock('@/components/Import/CategorizationStep', () => ({ onComplete }: any) => (
  <button onClick={() => onComplete(mockCategorized)}>stub-categorize</button>
))
jest.mock('@/components/Import/CompleteStep', () => ({ saveResult, saveError, onReset }: any) => (
  <div>
    <div data-testid="save-batch">{saveResult?.import_batch_id ?? 'ไม่มี'}</div>
    <div data-testid="save-error">{saveError ?? 'ไม่มี'}</div>
    <button onClick={onReset}>stub-reset</button>
  </div>
))

const commitCalls = () =>
  (global.fetch as jest.Mock).mock.calls
    .filter(([url]) => url === '/api/import/commit')
    .map(([, init]) => JSON.parse(init.body))

const mockCommit = (overrides: Record<string, unknown> = {}) => {
  global.fetch = jest.fn().mockImplementation(async (_url: string, init: any) => {
    const body = JSON.parse(init.body)
    if (body.action === 'dedup') {
      return {
        ok: true,
        json: async () => ({
          success: true,
          import_batch_id: '44444444-4444-4444-4444-444444444444',
          saved: 1,
          counts: { pending_review_category: 1 },
          products: [{ id: '55555555-5555-5555-5555-555555555555', name_th: 'ปากกาลูกลื่น', status: 'pending_review_category' }],
          ...overrides
        })
      }
    }
    return { ok: true, json: async () => ({ success: true, updated: 1 }) }
  }) as unknown as typeof fetch
}

/** เดินจากขั้นแรกจนจบขั้นตรวจของซ้ำ (ซึ่งเป็นจุดที่บันทึกลงฐานข้อมูลครั้งแรก) */
const runToDedup = async () => {
  fireEvent.click(screen.getByText('stub-upload'))
  fireEvent.click(screen.getByText('stub-clean'))
  fireEvent.click(screen.getByText('stub-dedup'))
  await waitFor(() => expect(commitCalls().length).toBeGreaterThan(0))
  // รอแค่ "ยิงคำขอแล้ว" ยังไม่พอ — ผลลัพธ์ยังไม่ถูกเก็บลง saveResult ขั้นจัดหมวดที่กดต่อ
  // จึงบ่นว่ายังไม่ได้บันทึกขั้นตรวจของซ้ำแบบสุ่ม ๆ ปล่อยให้ microtask ที่ค้างอยู่จบก่อน
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0))
  })
}

describe('WizardTab — กันบันทึกซ้ำและรายงานผลตามจริง', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    mockDeduped = defaultDeduped
    mockCategorized = defaultCategorized
    mockCommit()
  })

  it('ส่ง wizard_run_id ไปกับการบันทึกทุกครั้ง', async () => {
    render(<WizardTab />)
    await runToDedup()

    const [dedupCall] = commitCalls()
    expect(dedupCall.action).toBe('dedup')
    expect(typeof dedupCall.wizard_run_id).toBe('string')
    expect(dedupCall.wizard_run_id.length).toBeGreaterThanOrEqual(8)
  })

  it('ย้อนกลับไปขั้นตรวจของซ้ำแล้วเดินหน้าใหม่ ยังใช้ wizard_run_id เดิม', async () => {
    render(<WizardTab />)
    await runToDedup()

    // แถบขั้นตอนให้กดย้อนกลับได้ — นี่คือเส้นทางที่เคยทำให้เกิด batch ซ้ำ
    fireEvent.click(screen.getByTestId('wizard-step-button-2'))
    fireEvent.click(screen.getByText('stub-dedup'))
    await waitFor(() => expect(commitCalls().filter((c) => c.action === 'dedup')).toHaveLength(2))

    const dedupCalls = commitCalls().filter((c) => c.action === 'dedup')
    expect(dedupCalls[1].wizard_run_id).toBe(dedupCalls[0].wizard_run_id)
  })

  it('กดเริ่มใหม่แล้วได้ wizard_run_id ใหม่ ไม่ไปทับ batch เดิม', async () => {
    render(<WizardTab />)
    await runToDedup()
    fireEvent.click(screen.getByText('stub-categorize'))
    await waitFor(() => expect(screen.getByTestId('save-batch')).toHaveTextContent('44444444'))

    fireEvent.click(screen.getByText('stub-reset'))
    await runToDedup()

    const dedupCalls = commitCalls().filter((c) => c.action === 'dedup')
    expect(dedupCalls).toHaveLength(2)
    expect(dedupCalls[1].wizard_run_id).not.toBe(dedupCalls[0].wizard_run_id)
  })

  it('กดเริ่มใหม่แล้วล้างผลบันทึกของรอบก่อนทิ้ง', async () => {
    render(<WizardTab />)
    await runToDedup()
    fireEvent.click(screen.getByText('stub-categorize'))
    await waitFor(() => expect(screen.getByTestId('save-batch')).toHaveTextContent('44444444'))

    fireEvent.click(screen.getByText('stub-reset'))

    // กลับมาถึงหน้าสรุปอีกครั้งโดยไม่ได้บันทึกอะไรเลย ต้องไม่เห็นผลของรอบก่อน
    fireEvent.click(screen.getByText('stub-upload'))
    fireEvent.click(screen.getByText('stub-clean'))
    fireEvent.click(screen.getByTestId('wizard-step-button-0'))
    expect(screen.queryByTestId('save-batch')).not.toBeInTheDocument()
  })

  it('บันทึกหมวดหมู่ไม่ได้เพราะยังไม่มี batch ต้องขึ้นข้อความ ไม่ใช่เงียบ', async () => {
    // ขั้นตรวจของซ้ำล้มเหลว จึงไม่มี import_batch_id ให้ขั้นจัดหมวดใช้ต่อ
    global.fetch = jest.fn().mockResolvedValue({
      ok: false,
      json: async () => ({ success: false, error: 'backend ล่ม' })
    }) as unknown as typeof fetch

    render(<WizardTab />)
    fireEvent.click(screen.getByText('stub-upload'))
    fireEvent.click(screen.getByText('stub-clean'))
    fireEvent.click(screen.getByText('stub-dedup'))
    fireEvent.click(screen.getByText('stub-categorize'))

    await waitFor(() => {
      expect(screen.getByTestId('save-error')).toHaveTextContent('ยังไม่ได้บันทึกรายการจากขั้นตรวจของซ้ำ')
    })
  })

  it('จับคู่สินค้ากับรายการที่บันทึกไว้ไม่ได้ ต้องขึ้นข้อความ ไม่ใช่เงียบ', async () => {
    // ฝั่งเซิร์ฟเวอร์คืนชื่อที่ไม่ตรงกับข้อมูลในเบราว์เซอร์ จับคู่ไม่ได้สักตัว
    mockCommit({ products: [{ id: '66666666-6666-6666-6666-666666666666', name_th: 'ชื่อที่ไม่ตรงกัน', status: 'pending_review_category' }] })

    render(<WizardTab />)
    await runToDedup()
    fireEvent.click(screen.getByText('stub-categorize'))

    await waitFor(() => {
      expect(screen.getByTestId('save-error')).toHaveTextContent('จับคู่สินค้ากับรายการที่บันทึกไว้ไม่ได้')
    })
  })

  it('ส่ง sku, barcode, price, cost, unit_name ไปกับ /api/import/commit', async () => {
    mockDeduped = [{
      _cleaned_name: 'ปากกาลูกลื่น',
      price: 25,
      cost: 12,
      sku: 'SKU-99',
      barcode: '8850001234567',
      unit_name: 'ด้าม',
      _bucket: 'new',
      _source: 'backend'
    }]

    render(<WizardTab />)
    await runToDedup()

    const [dedupCall] = commitCalls()
    expect(dedupCall.items[0]).toMatchObject({
      name_th: 'ปากกาลูกลื่น',
      price: 25,
      cost: 12,
      sku: 'SKU-99',
      barcode: '8850001234567',
      unit_name: 'ด้าม'
    })
  })

  it('ชื่อที่บันทึกเป็นชื่อสินค้าคือข้อความเดิมในไฟล์ ชื่อที่ล้างแล้วส่งไปแยกต่างหาก', async () => {
    // ไฟล์ทั่วไปไม่มีคอลัมน์ชื่อ name_th/name — เคยตกไปใช้ _cleaned_name เป็นชื่อสินค้า
    // ชื่อในสตอกจึงกลายเป็น "25x17cm 5114 imm" แทนที่คนพิมพ์ไว้
    const original = 'กระจกด้ามจับ 25*17CM #5114 IMM'
    const cleaned = 'กระจกด้ามจับ 25x17cm 5114 imm'
    mockDeduped = [{
      'ชื่อสินค้า': original,
      _original_name: original,
      _cleaned_name: cleaned,
      _bucket: 'new',
      _source: 'backend'
    }]

    render(<WizardTab />)
    await runToDedup()

    const [dedupCall] = commitCalls()
    expect(dedupCall.items[0].name_th).toBe(original)
    expect(dedupCall.items[0].cleaned_name).toBe(cleaned)
  })

  it('ขั้นจัดหมวดยังจับคู่สินค้าที่บันทึกด้วยชื่อเดิมในไฟล์ได้', async () => {
    const original = 'กระจกด้ามจับ 25*17CM #5114 IMM'
    const cleaned = 'กระจกด้ามจับ 25x17cm 5114 imm'
    mockDeduped = [{ _original_name: original, _cleaned_name: cleaned, _bucket: 'new', _source: 'backend' }]
    mockCategorized = [{
      _original_name: original,
      _cleaned_name: cleaned,
      _bucket: 'new',
      _source: 'backend',
      _suggested_category: 'ของใช้ในบ้าน',
      _suggested_category_id: '33333333-3333-3333-3333-333333333333',
      _confidence: 0.8
    }]
    mockCommit({ products: [{ id: '55555555-5555-5555-5555-555555555555', name_th: original, status: 'pending_review_category' }] })

    render(<WizardTab />)
    await runToDedup()
    fireEvent.click(screen.getByText('stub-categorize'))

    await waitFor(() => expect(commitCalls().filter((c) => c.action === 'categorize')).toHaveLength(1))
    const [categorizeCall] = commitCalls().filter((c) => c.action === 'categorize')
    expect(categorizeCall.assignments).toEqual([
      expect.objectContaining({ product_id: '55555555-5555-5555-5555-555555555555' })
    ])
  })

  it('ส่ง auto_approved เฉพาะตัวที่เครื่องอนุมัติเองและคนไม่ได้กดปฏิเสธ', async () => {
    const base = { _bucket: 'new' as const, _source: 'backend' as const, _suggested_category: 'เครื่องเขียน', _confidence: 0.9 }
    const categoryId = '33333333-3333-3333-3333-333333333333'
    mockDeduped = [
      { ...base, _original_name: 'ปากกา' },
      { ...base, _original_name: 'ดินสอ' },
      { ...base, _original_name: 'ยางลบ' },
    ]
    mockCategorized = [
      { ...base, _original_name: 'ปากกา', _suggested_category_id: categoryId, _category_auto_approved: true, _status: 'approve' },
      { ...base, _original_name: 'ดินสอ', _suggested_category_id: categoryId, _category_auto_approved: true, _status: 'reject' },
      { ...base, _original_name: 'ยางลบ', _suggested_category_id: categoryId, _status: 'approve' },
    ]
    mockCommit({ products: [
      { id: '55555555-5555-5555-5555-555555555551', name_th: 'ปากกา', status: 'pending_review_category' },
      { id: '55555555-5555-5555-5555-555555555552', name_th: 'ดินสอ', status: 'pending_review_category' },
      { id: '55555555-5555-5555-5555-555555555553', name_th: 'ยางลบ', status: 'pending_review_category' },
    ] })

    render(<WizardTab />)
    await runToDedup()
    fireEvent.click(screen.getByText('stub-categorize'))

    await waitFor(() => expect(commitCalls().filter((c) => c.action === 'categorize')).toHaveLength(1))
    const [categorizeCall] = commitCalls().filter((c) => c.action === 'categorize')
    expect(categorizeCall.assignments.map((a: { auto_approved: boolean }) => a.auto_approved)).toEqual([true, false, false])
  })

  it('เมื่อไม่มีสินค้าใหม่หลัง dedup สามารถกดดูสรุปผลการนำเข้าเพื่อไปยัง CompleteStep ได้', async () => {
    mockDeduped = [{
      _cleaned_name: 'ปากกาลูกลื่น',
      _bucket: 'duplicate',
      _source: 'backend',
      _similarity: 0.99,
      _matched_product_id: '55555555-5555-4555-8555-555555555555'
    }]

    render(<WizardTab />)
    await runToDedup()

    fireEvent.click(await screen.findByRole('button', { name: /ดูสรุปผลการนำเข้า/ }))
    expect(await screen.findByTestId('save-batch')).toHaveTextContent('44444444')
  })
})

describe('WizardTab — โหมดเริ่มต้น', () => {
  it('เริ่มที่โหมดอัปโหลดถ้าไม่ได้บอก', () => {
    render(<WizardTab />)
    expect(screen.getByText('stub-upload')).toHaveAttribute('data-import-mode', 'upload')
  })

  it('เริ่มที่โหมดเลือกไฟล์เดิมเมื่อหน้า /import ส่ง initialMode มา', () => {
    render(<WizardTab initialMode="storage" />)
    expect(screen.getByText('stub-upload')).toHaveAttribute('data-import-mode', 'storage')
  })
})
