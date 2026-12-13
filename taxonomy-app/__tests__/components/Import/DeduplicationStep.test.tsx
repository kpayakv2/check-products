import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import DeduplicationStep from '@/components/Import/DeduplicationStep'
import type { WizardItem } from '@/types/import'

jest.mock('framer-motion', () => ({
  motion: {
    div: ({ children, ...props }: any) => <div {...props}>{children}</div>
  },
  AnimatePresence: ({ children }: any) => <>{children}</>
}))

jest.mock('lucide-react', () => new Proxy({}, {
  get: (_t, prop) => (props: any) => <div data-testid={`mock-icon-${String(prop)}`} {...props} />
}))

/**
 * โซนรีวิวคือรายการที่คะแนนก้ำกึ่ง 0.80-0.94 — ทำ backend ปลอมให้คืนคะแนนในช่วงนั้น
 * เพื่อให้ทุกตัวตกลงมาอยู่ในโซนที่ต้องให้คนตัดสิน
 */
const mockBackend = (
  pairs: unknown[],
  flags: { fallback_active?: boolean; system_warnings?: string[] } = {}
) => {
  global.fetch = jest.fn().mockResolvedValue({
    ok: true,
    json: async () => ({
      results: pairs,
      fallback_active: flags.fallback_active ?? false,
      system_warnings: flags.system_warnings ?? []
    })
  }) as unknown as typeof fetch
}

const cleanedData: WizardItem[] = [
  { _cleaned_name: 'ปากกาลูกลื่น สีน้ำเงิน', price: 15 },
  { _cleaned_name: 'สมุดโน้ต A5', price: 45 }
]

const reviewPairs = [
  {
    newProduct: 'ปากกาลูกลื่น สีน้ำเงิน',
    oldProduct: 'ปากกาลูกลื่นน้ำเงิน',
    oldProductId: '11111111-1111-1111-1111-111111111111',
    oldPrice: 16,
    similarity: 0.88
  },
  {
    newProduct: 'สมุดโน้ต A5',
    oldProduct: 'สมุดโน้ต ขนาด A5',
    oldProductId: '22222222-2222-2222-2222-222222222222',
    oldPrice: 44,
    similarity: 0.85
  }
]

const renderStep = async (onComplete = jest.fn()) => {
  render(<DeduplicationStep cleanedData={cleanedData} onComplete={onComplete} onBack={jest.fn()} />)
  await waitFor(() => {
    expect(screen.getByText(/สินค้าชิ้นนี้ซ้ำกับของในสตอกหรือไม่/)).toBeInTheDocument()
  })
  return onComplete
}

/** อ่านผลของรายการหนึ่งจาก payload ที่ส่งออกไปตอนกดดำเนินการต่อ */
const bucketOf = (onComplete: jest.Mock, name: string) => {
  const deduped: WizardItem[] = onComplete.mock.calls[0][0]
  return deduped.find((item) => item._cleaned_name === name)?._bucket
}

const proceed = () => fireEvent.click(screen.getByRole('button', { name: /ดำเนินการต่อ/ }))

describe('DeduplicationStep — โซนรีวิวตัดสินได้จริง', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    mockBackend(reviewPairs)
  })

  it('ตรวจทีละรายการ และเลื่อนไปรายการถัดไปหลังตัดสิน', async () => {
    await renderStep()

    expect(screen.getByText('1 / 2')).toBeInTheDocument()
    expect(screen.getByText('ปากกาลูกลื่น สีน้ำเงิน')).toBeInTheDocument()

    fireEvent.keyDown(window, { key: 'a', code: 'KeyA' })

    expect(screen.getByText('2 / 2')).toBeInTheDocument()
    expect(screen.getByText('สมุดโน้ต A5')).toBeInTheDocument()
  })

  it('ปุ่ม A ตัดสินว่าซ้ำ และผลติดไปกับข้อมูลที่ส่งออก', async () => {
    const onComplete = await renderStep()

    fireEvent.keyDown(window, { key: 'a', code: 'KeyA' })
    proceed()

    expect(bucketOf(onComplete, 'ปากกาลูกลื่น สีน้ำเงิน')).toBe('duplicate')
  })

  it('ปุ่ม D ตัดสินว่าเป็นของใหม่', async () => {
    const onComplete = await renderStep()

    fireEvent.keyDown(window, { key: 'd', code: 'KeyD' })
    proceed()

    expect(bucketOf(onComplete, 'ปากกาลูกลื่น สีน้ำเงิน')).toBe('new')
  })

  it('ปุ่ม S ข้ามไว้ก่อน คงสถานะรอตรวจเพื่อไปทำต่อที่หน้า Verify', async () => {
    const onComplete = await renderStep()

    fireEvent.keyDown(window, { key: 's', code: 'KeyS' })
    proceed()

    expect(bucketOf(onComplete, 'ปากกาลูกลื่น สีน้ำเงิน')).toBe('review')
  })

  it('รองรับผังแป้นไทย — ฟ ก ห ทำงานเหมือน A D S', async () => {
    const onComplete = await renderStep()

    fireEvent.keyDown(window, { key: 'ฟ', code: 'KeyA' })
    fireEvent.keyDown(window, { key: 'ก', code: 'KeyD' })
    proceed()

    expect(bucketOf(onComplete, 'ปากกาลูกลื่น สีน้ำเงิน')).toBe('duplicate')
    expect(bucketOf(onComplete, 'สมุดโน้ต A5')).toBe('new')
  })

  it('ปุ่มลูกศรทำงานเหมือนกัน', async () => {
    const onComplete = await renderStep()

    fireEvent.keyDown(window, { key: 'ArrowLeft', code: 'ArrowLeft' })
    proceed()

    expect(bucketOf(onComplete, 'ปากกาลูกลื่น สีน้ำเงิน')).toBe('duplicate')
  })

  it('กดปุ่มบนหน้าจอแทนคีย์ลัดได้ผลเหมือนกัน', async () => {
    const onComplete = await renderStep()

    fireEvent.click(screen.getByRole('button', { name: /ซ้ำ — มีอยู่แล้วในสตอก/ }))
    proceed()

    expect(bucketOf(onComplete, 'ปากกาลูกลื่น สีน้ำเงิน')).toBe('duplicate')
  })

  it('คีย์ลัดไม่ทำงานขณะพิมพ์อยู่ในช่องกรอกข้อความ', async () => {
    const onComplete = await renderStep()

    const input = document.createElement('input')
    document.body.appendChild(input)
    input.focus()

    fireEvent.keyDown(window, { key: 'a', code: 'KeyA' })

    // ยังอยู่รายการเดิม ไม่ถูกตัดสิน
    expect(screen.getByText('1 / 2')).toBeInTheDocument()

    input.remove()
    proceed()
    expect(bucketOf(onComplete, 'ปากกาลูกลื่น สีน้ำเงิน')).toBe('review')
  })

  it('รายการที่ยังไม่ได้ตัดสินคงสถานะรอตรวจไว้ กดดำเนินการต่อได้เลย', async () => {
    const onComplete = await renderStep()

    proceed()

    expect(bucketOf(onComplete, 'ปากกาลูกลื่น สีน้ำเงิน')).toBe('review')
    expect(bucketOf(onComplete, 'สมุดโน้ต A5')).toBe('review')
  })

  it('ตัดสินครบทุกรายการแล้วขึ้นข้อความว่าตรวจครบ', async () => {
    await renderStep()

    fireEvent.keyDown(window, { key: 'a', code: 'KeyA' })
    fireEvent.keyDown(window, { key: 'd', code: 'KeyD' })

    expect(screen.getByText(/ตรวจครบทั้ง 2 รายการแล้ว/)).toBeInTheDocument()
  })

  it('ส่ง barcodes ไปยัง /import-dedup และแสดงหลักฐานราคาทุน บาร์โค้ด และป้ายตรงบาร์โค้ด', async () => {
    const itemsWithEvidence: WizardItem[] = [
      { _cleaned_name: 'นมจืด 200 มล.', price: 15, cost: 10, barcode: '8850001234567' }
    ]
    mockBackend([
      {
        newProduct: 'นมจืด 200 มล.',
        oldProduct: 'นมจืดพาสเจอร์ไรส์ 200 มล.',
        oldProductId: '33333333-3333-3333-3333-333333333333',
        oldPrice: 15,
        oldCost: 9,
        oldBarcode: '8850001234567',
        matchedBy: 'barcode_exact',
        similarity: 0.90
      }
    ])

    render(<DeduplicationStep cleanedData={itemsWithEvidence} onComplete={jest.fn()} onBack={jest.fn()} />)
    await waitFor(() => {
      expect(screen.getByText('ตรงบาร์โค้ด')).toBeInTheDocument()
    })

    const [, fetchInit] = (global.fetch as jest.Mock).mock.calls[0]
    expect(JSON.parse(String(fetchInit.body))).toMatchObject({
      products: ['นมจืด 200 มล.'],
      barcodes: ['8850001234567']
    })
    expect(screen.getByText('ทุน ฿10')).toBeInTheDocument()
    expect(screen.getByText('ทุน ฿9')).toBeInTheDocument()
    expect(screen.getAllByText('บาร์โค้ด: 8850001234567')).toHaveLength(2)
  })
  it('ส่งชื่อตามไฟล์ให้ /import-dedup (ML เทรนจากชื่อดิบ) แล้วผูกผลกลับเข้ารายการเดิมได้', async () => {
    const items: WizardItem[] = [
      { name_th: 'ปากกาลูกลื่น (สีน้ำเงิน)', _cleaned_name: 'ปากกาลูกลื่น สีน้ำเงิน', price: 15 }
    ]
    mockBackend([{ ...reviewPairs[0], newProduct: 'ปากกาลูกลื่น (สีน้ำเงิน)' }])
    const onComplete = jest.fn()

    render(<DeduplicationStep cleanedData={items} onComplete={onComplete} onBack={jest.fn()} />)
    await waitFor(() => {
      expect(screen.getByText(/สินค้าชิ้นนี้ซ้ำกับของในสตอกหรือไม่/)).toBeInTheDocument()
    })

    const [, fetchInit] = (global.fetch as jest.Mock).mock.calls[0]
    expect(JSON.parse(String(fetchInit.body)).products).toEqual(['ปากกาลูกลื่น (สีน้ำเงิน)'])

    proceed()
    const [item] = onComplete.mock.calls[0][0] as WizardItem[]
    expect(item._bucket).toBe('review')
    expect(item._matched_id).toBe(reviewPairs[0].oldProductId)
  })

  it('คู่ที่ ML ได้สิทธิ์ตัดสินว่าไม่ซ้ำ ไม่เข้าคิวรีวิว แต่นับเป็นของใหม่พร้อมป้ายว่าเครื่องตัดสิน', async () => {
    mockBackend([
      { ...reviewPairs[0], identityVerdict: 'needs_judgment', mlAutoNew: true, mlDifferentProbability: 0.97 },
      { ...reviewPairs[1], identityVerdict: 'needs_judgment', mlAutoNew: false }
    ])
    const onComplete = jest.fn()
    render(<DeduplicationStep cleanedData={cleanedData} onComplete={onComplete} onBack={jest.fn()} />)
    await waitFor(() => {
      expect(screen.getByText(/สินค้าชิ้นนี้ซ้ำกับของในสตอกหรือไม่/)).toBeInTheDocument()
    })
    expect(screen.getByText(/ML ตัดสินว่าเป็นของใหม่ 1 รายการ/)).toBeInTheDocument()

    proceed()
    const deduped: WizardItem[] = onComplete.mock.calls[0][0]
    const auto = deduped.find((item) => item._cleaned_name === 'ปากกาลูกลื่น สีน้ำเงิน')!
    expect(auto._bucket).toBe('new')
    expect(auto._ml_auto_new).toBe(true)
    expect(auto._matched_id).toBe(reviewPairs[0].oldProductId)
    expect(bucketOf(onComplete, 'สมุดโน้ต A5')).toBe('review')
  })
})

describe('DeduplicationStep — บอกให้คนเห็นเมื่อโมเดล ML ตรวจซ้ำไม่ได้ทำงาน', () => {
  beforeEach(() => jest.clearAllMocks())

  it('ระบบสำรองทำงานอยู่ → แสดงแถบเตือนบนหน้าพร้อมเหตุผลจากระบบ และยังตรวจรายการต่อได้', async () => {
    mockBackend(reviewPairs, {
      fallback_active: true,
      system_warnings: ['โมเดล ML ตรวจซ้ำยังไม่พร้อมใช้งาน', 'โหลดไฟล์โมเดลไม่ขึ้น (EOFError) ต้องเทรนใหม่']
    })
    await renderStep()

    const banner = screen.getByRole('alert', { name: /ไม่ได้ใช้โมเดล ML/ })
    expect(banner).toHaveTextContent('โหลดไฟล์โมเดลไม่ขึ้น (EOFError) ต้องเทรนใหม่')
    expect(banner).toHaveTextContent('โมเดล ML ตรวจซ้ำยังไม่พร้อมใช้งาน')
    // ข้อมูลยังมาจากระบบจริง ไม่ใช่ข้อมูลจำลอง
    expect(screen.queryByText('ระบบประมวลผลอัจฉริยะไม่พร้อมใช้งาน')).not.toBeInTheDocument()
    expect(screen.getByText('1 / 2')).toBeInTheDocument()
  })

  it('โมเดลพร้อม → ไม่มีแถบเตือน', async () => {
    mockBackend(reviewPairs)
    await renderStep()

    expect(screen.queryByRole('alert', { name: /ไม่ได้ใช้โมเดล ML/ })).not.toBeInTheDocument()
  })

  it('ผลจาก backend ไม่ใช่รูปแบบที่ตกลงไว้ → ไม่เดาเอา ขึ้นว่าระบบไม่พร้อม', async () => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => reviewPairs // รูปแบบเก่า: list เปล่า ไม่มีธง
    }) as unknown as typeof fetch
    render(<DeduplicationStep cleanedData={cleanedData} onComplete={jest.fn()} onBack={jest.fn()} />)

    await waitFor(() => {
      expect(screen.getByText('ระบบประมวลผลอัจฉริยะไม่พร้อมใช้งาน')).toBeInTheDocument()
    })
  })
})
