/**
 * withErrorHandling: ข้อผิดพลาด foreign key (23503) จาก Postgres เป็นความผิดของคำขอ
 * ไม่ใช่ความผิดของระบบ — ต้องไม่ตอบ 500 ตาม API Contract ใน AGENTS.md
 *
 * @jest-environment node
 */
import { withErrorHandling } from '@/utils/error-handler'

const run = async (error: unknown) => {
  const res = (await withErrorHandling(async () => {
    throw error
  })) as Response
  return { status: res.status, body: await res.json() }
}

describe('withErrorHandling — foreign key 23503', () => {
  it('ลบแถวที่ยังถูกอ้างถึง → 409 พร้อมข้อความไทย', async () => {
    const { status, body } = await run({
      code: '23503',
      message: 'update or delete on table "taxonomy_nodes" violates foreign key constraint "products_category_id_fkey" on table "products"',
      details: 'Key (id)=(x) is still referenced from table "products".'
    })

    expect(status).toBe(409)
    expect(body.success).toBe(false)
    expect(body.error).toContain('ยังมีข้อมูลอื่นอ้างถึง')
  })

  it('เขียนแถวที่ชี้ไปหาสิ่งที่ไม่มีอยู่ → 400', async () => {
    const { status, body } = await run({
      code: '23503',
      message: 'insert or update on table "products" violates foreign key constraint "products_category_id_fkey"',
      details: 'Key (category_id)=(x) is not present in table "taxonomy_nodes".'
    })

    expect(status).toBe(400)
    expect(body.success).toBe(false)
    expect(body.error).toContain('ไม่มีอยู่จริง')
  })

  it('ข้อผิดพลาดอื่นที่ไม่รู้จักยังเป็น 500', async () => {
    const { status, body } = await run(new Error('boom'))

    expect(status).toBe(500)
    expect(body.success).toBe(false)
  })
})
