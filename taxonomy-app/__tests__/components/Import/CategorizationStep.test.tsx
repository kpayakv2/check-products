import { render, waitFor } from '@testing-library/react'
import CategorizationStep from '@/components/Import/CategorizationStep'
import type { WizardItem } from '@/types/import'

jest.mock('framer-motion', () => ({
  motion: new Proxy({}, {
    get: () => ({ children, ...props }: any) => <div {...props}>{children}</div>
  }),
  AnimatePresence: ({ children }: any) => <>{children}</>
}))

jest.mock('lucide-react', () => new Proxy({}, {
  get: (_t, prop) => (props: any) => <div data-testid={`mock-icon-${String(prop)}`} {...props} />
}))

const classifyBodies = () =>
  (global.fetch as jest.Mock).mock.calls
    .filter(([url]) => String(url).includes('/api/classify/category'))
    .map(([, init]) => JSON.parse(init.body))

describe('CategorizationStep — ชื่อที่ส่งให้ตัวทายหมวด', () => {
  beforeEach(() => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ category_id: 'c1', category_name: 'ของใช้ในบ้าน', confidence: 0.9 })
    }) as unknown as typeof fetch
  })

  it('ส่งชื่อเดิมในไฟล์ ไม่ใช่ชื่อที่ล้างแล้ว', async () => {
    // โมเดลจัดหมวดเทรนจากชื่อดิบ — ส่งชื่อดิบได้ 531/595 ส่งชื่อที่ล้างแล้วได้ 527/595
    const item: WizardItem = {
      _original_name: 'กระจกด้ามจับ 25*17CM #5114 IMM',
      _cleaned_name: 'กระจกด้ามจับ 25x17cm 5114 imm',
      _bucket: 'new'
    }
    render(<CategorizationStep dedupedData={[item]} onComplete={jest.fn()} />)

    await waitFor(() => expect(classifyBodies()).toHaveLength(1))
    expect(classifyBodies()[0].product_name).toBe('กระจกด้ามจับ 25*17CM #5114 IMM')
  })

  it('ไม่มีชื่อเดิม (ข้อมูลรุ่นเก่า) ใช้ชื่อที่ล้างแล้วแทน', async () => {
    render(<CategorizationStep dedupedData={[{ _cleaned_name: 'ปากกาลูกลื่น', _bucket: 'new' }]} onComplete={jest.fn()} />)

    await waitFor(() => expect(classifyBodies()).toHaveLength(1))
    expect(classifyBodies()[0].product_name).toBe('ปากกาลูกลื่น')
  })
})
