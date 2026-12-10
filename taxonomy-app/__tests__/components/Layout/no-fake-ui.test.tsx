/**
 * หัวเว็บและเมนูข้างเคยแสดงของที่ไม่ได้มาจากระบบจริง:
 * - กระดิ่งแจ้งเตือน 3 รายการที่เขียนตายไว้ในโค้ด (ขึ้นเลข 3 ตลอด)
 * - ช่อง "ค้นหาข้อมูล..." ที่พิมพ์ได้แต่ไม่ได้ต่อกับอะไร
 * - อีเมล admin@company.com และปุ่ม "ตั้งค่าบัญชี" ทั้งที่ระบบไม่มีบัญชีผู้ใช้ (ดู AGENTS.md → Authentication)
 * - การ์ด "All Systems Green" ที่ขึ้นเขียวแม้ FastAPI ล่ม และ "Build Signature" ที่ไม่ใช่เวอร์ชันจริง
 * ของพวกนี้ทำให้คนเชื่อสิ่งที่ไม่จริง จึงต้องไม่กลับมาอีก
 */
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Header from '@/components/Layout/Header'
import Sidebar from '@/components/Layout/Sidebar'

jest.mock('next/navigation', () => ({
  useRouter: () => ({ push: jest.fn(), refresh: jest.fn() }),
  usePathname: () => '/',
}))

describe('Header — ไม่มี UI ปลอม', () => {
  it('ไม่มีกระดิ่งแจ้งเตือนที่ใช้ข้อมูลเขียนตาย', () => {
    render(<Header />)
    expect(screen.queryByRole('button', { name: /การแจ้งเตือน/ })).toBeNull()
  })

  it('ไม่มีช่องค้นหาที่ไม่ได้ต่อกับอะไร', () => {
    render(<Header />)
    expect(screen.queryByRole('searchbox')).toBeNull()
  })

  it('เมนูผู้ใช้ไม่แสดงอีเมลปลอมหรือปุ่มที่กดแล้วไม่ทำอะไร แต่ยังออกจากระบบได้', async () => {
    const user = userEvent.setup()
    render(<Header />)
    await user.click(screen.getByRole('button', { name: 'เมนูผู้ใช้งาน' }))

    expect(screen.queryByText('admin@company.com')).toBeNull()
    expect(screen.queryByText('ตั้งค่าบัญชี')).toBeNull()
    expect(await screen.findByText('ออกจากระบบ')).toBeInTheDocument()
  })
})

describe('Sidebar — ไม่มีสถานะระบบปลอม', () => {
  it('ไม่แสดง "All Systems Green" หรือ build signature ที่เขียนตาย', () => {
    render(<Sidebar />)
    expect(screen.queryByText(/All Systems Green/i)).toBeNull()
    expect(screen.queryByText(/Service Status/i)).toBeNull()
    expect(screen.queryByText(/phayak-nexus/i)).toBeNull()
  })

  it('เมนูนำทางยังครบ', () => {
    render(<Sidebar />)
    expect(screen.getByRole('navigation', { name: 'เมนูหลัก' })).toBeInTheDocument()
    expect(screen.getAllByRole('link')).toHaveLength(7)
  })
})
