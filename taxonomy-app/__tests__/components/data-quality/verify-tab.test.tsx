/**
 * แท็บ Verify คือที่ทำงานของงานตรวจ 368 รายการ แต่เดิมเขียน DB ตรงด้วย anon key
 * ซึ่ง RLS กรองแถวทิ้งเงียบ ๆ — กดแล้วไม่มีอะไรเกิดขึ้น และไม่มี error ให้เห็นด้วย
 * เทสต์ชุดนี้ล็อกว่าทุกคำตัดสินต้องผ่าน API route ที่ใช้ service role และต้องเชื่อ
 * ผลลัพธ์จาก route จริง ๆ ไม่ใช่ตัดรายการออกจากจอไปก่อน
 */
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

const products = [
  {
    id: '11111111-1111-4111-8111-111111111111',
    name_th: 'ปากกาลูกลื่น สีน้ำเงิน',
    status: 'pending_review_dedup',
    confidence_score: 0.8,
    price: 25,
    cost: 12,
    barcode: '8850001112223',
    unit_name: 'ด้าม',
    category_id: '22222222-2222-4222-8222-222222222222',
    metadata: { duplicate_of: 'ปากกาลูกลื่น น้ำเงิน', similarity_score: 0.93, clean_name: 'ปากกาลูกลื่น' },
    created_at: '2026-08-01T00:00:00Z'
  }
]

let mockCount = 1
const rangeCalls: Array<[number, number]> = []

const taxonomy = [{ id: '22222222-2222-4222-8222-222222222222', name_th: 'เครื่องเขียน' }]

jest.mock('@/utils/supabase', () => {
  const makeChain = (table: string, options?: { head?: boolean }) => {
    const chain: any = {
      eq: () => chain,
      order: () => chain,
      limit: () => chain,
      range: (from: number, to: number) => {
        rangeCalls.push([from, to])
        return chain
      },
      then: (resolve: (value: unknown) => unknown) => {
        if (options?.head) return Promise.resolve({ count: mockCount }).then(resolve)
        if (table === 'taxonomy_nodes') return Promise.resolve({ data: taxonomy }).then(resolve)
        return Promise.resolve({ data: products }).then(resolve)
      }
    }
    return chain
  }
  return {
    supabase: {
      from: (table: string) => ({
        select: (_columns?: string, options?: { head?: boolean }) => makeChain(table, options)
      })
    }
  }
})

jest.mock('react-hot-toast', () => ({ toast: { error: jest.fn(), success: jest.fn() } }))

import { toast } from 'react-hot-toast'
import VerifyTab from '@/components/data-quality/VerifyTab'

const toastError = toast.error as jest.Mock
let fetchMock: jest.Mock

const mockFetch = (response: { ok: boolean; status?: number; body?: unknown }) => {
  fetchMock = jest.fn(async () => ({
    ok: response.ok,
    status: response.status ?? (response.ok ? 200 : 500),
    json: async () => response.body ?? { success: response.ok }
  }))
  global.fetch = fetchMock as unknown as typeof fetch
}

const verifyCalls = () => fetchMock.mock.calls.filter(call => String(call[0]).includes('/api/verify'))

const bodyOf = (index: number) => JSON.parse(String((verifyCalls()[index][1] as RequestInit).body))

beforeEach(() => {
  mockCount = 1
  rangeCalls.length = 0
  toastError.mockClear()
  mockFetch({ ok: true, body: { success: true } })
})

describe('ด่าน 1 ตรวจของซ้ำ', () => {
  it('ส่งคำตัดสิน "ไม่ซ้ำ" ผ่าน API route ที่ใช้ service role', async () => {
    render(<VerifyTab />)

    fireEvent.click(await screen.findByTestId('keep-btn'))

    await waitFor(() => expect(verifyCalls().length).toBe(1))
    expect(bodyOf(0)).toMatchObject({ product_id: products[0].id, action: 'keep' })
  })

  it('ส่งคำตัดสิน "ซ้ำจริง" ให้ route ลบให้ ไม่ลบเองด้วย anon key', async () => {
    render(<VerifyTab />)

    fireEvent.click(await screen.findByTestId('discard-btn'))

    await waitFor(() => expect(verifyCalls().length).toBe(1))
    expect(bodyOf(0)).toMatchObject({ product_id: products[0].id, action: 'discard' })
  })

  it('คงรายการไว้และบอกผู้ใช้ เมื่อ route บอกว่าไม่มีแถวไหนเปลี่ยน', async () => {
    mockFetch({ ok: false, status: 404, body: { success: false, error: 'ไม่พบสินค้ารายการนี้แล้ว' } })
    render(<VerifyTab />)

    fireEvent.click(await screen.findByTestId('keep-btn'))

    await waitFor(() => expect(toastError).toHaveBeenCalled())
    expect(screen.getByText('ปากกาลูกลื่น สีน้ำเงิน')).toBeInTheDocument()
  })
})

describe('ด่าน 2 ยืนยันหมวดหมู่', () => {
  const openCategoryTab = async () => {
    fireEvent.click(await screen.findByTestId('tab-verify-category'))
  }

  it('ส่งหมวดที่คนเลือกไปกับคำขอ', async () => {
    render(<VerifyTab />)
    await openCategoryTab()

    fireEvent.change(await screen.findByTestId('category-select'), {
      target: { value: taxonomy[0].id }
    })

    await waitFor(() => expect(verifyCalls().length).toBe(1))
    expect(bodyOf(0)).toMatchObject({ action: 'confirm_category', category_id: taxonomy[0].id })
  })

  it('ไม่ยิงคำขอเมื่อยังไม่ได้เลือกหมวดหมู่ (เดิมส่งค่าว่างไปเงียบ ๆ)', async () => {
    const originalCat = products[0].category_id
    products[0].category_id = '' as unknown as string
    try {
      render(<VerifyTab />)
      await openCategoryTab()

      fireEvent.click(await screen.findByTestId('confirm-category-btn'))

      await waitFor(() => expect(toastError).toHaveBeenCalled())
      expect(verifyCalls()).toHaveLength(0)
    } finally {
      products[0].category_id = originalCat
    }
  })

  it('ส่งค่าที่แก้ไข inline (ราคา หน่วยนับ บาร์โค้ด) ไปพร้อมการยืนยัน', async () => {
    render(<VerifyTab />)
    await openCategoryTab()

    fireEvent.change(await screen.findByTestId(`verify-price-${products[0].id}`), { target: { value: '39' } })
    fireEvent.change(screen.getByTestId(`verify-unit-${products[0].id}`), { target: { value: 'กล่อง' } })
    fireEvent.change(screen.getByTestId(`verify-barcode-${products[0].id}`), { target: { value: '8859999999999' } })
    fireEvent.click(screen.getByTestId('confirm-category-btn'))

    await waitFor(() => expect(verifyCalls().length).toBe(1))
    expect(bodyOf(0)).toMatchObject({
      action: 'confirm_category',
      category_id: taxonomy[0].id,
      price: 39,
      unit_name: 'กล่อง',
      barcode: '8859999999999'
    })
  })

  it('รองรับ batch approve รายการที่เลือก', async () => {
    render(<VerifyTab />)
    await openCategoryTab()

    fireEvent.click(await screen.findByTestId(`select-product-${products[0].id}`))
    fireEvent.click(screen.getByTestId('batch-approve-btn'))

    await waitFor(() => expect(verifyCalls().length).toBe(1))
    expect(bodyOf(0)).toMatchObject({
      action: 'batch_confirm_category',
      items: [{ product_id: products[0].id, category_id: taxonomy[0].id }]
    })
  })

  it('รองรับการเปลี่ยนหน้าด้วย pagination (.range)', async () => {
    mockCount = 25
    render(<VerifyTab />)

    fireEvent.click(await screen.findByTestId('verify-next-page'))

    await waitFor(() => {
      expect(rangeCalls.some(([from, to]) => from === 20 && to === 39)).toBe(true)
    })
  })
})
