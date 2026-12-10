import { test, expect } from '@playwright/test'
import { createClient } from '@supabase/supabase-js'
import { config as loadEnv } from 'dotenv'
import path from 'path'

/**
 * Import wizard ขั้นจัดหมวด: เครื่องอนุมัติหมวดเองเมื่อได้สิทธิ์ (มติเจ้าของ 2026-12-10)
 *
 * - "ไขควงทดสอบระบบ E2E" ตัวทายหมวดมั่นใจ ~0.93 → อนุมัติทันที ติดป้าย ml_auto ไม่ประทับ reviewed_at
 * - "ซซซทดสอบระบบไม่มีความหมาย" มั่นใจ ~0.10 → รอคนตรวจที่หน้า Verify
 * ทั้งสองชื่อไม่คล้ายสินค้าในสตอกจนเข้าโซนรีวิว จึงผ่านขั้นตรวจซ้ำเป็นของใหม่
 *
 * ต้องมี FastAPI ที่ 127.0.0.1:8000 และโมเดลจัดหมวดที่เปิดสิทธิ์แล้ว (/api/classify/retrain)
 * ลบสินค้าและ batch ที่สร้างทิ้งตอนจบ
 */
loadEnv({ path: path.resolve(__dirname, '..', '.env.local') })
const db = createClient(process.env.SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!)

const CONFIDENT = 'ไขควงทดสอบระบบ E2E'
const UNSURE = 'ซซซทดสอบระบบไม่มีความหมาย'
const startedAt = new Date().toISOString()

type Row = { id: string; name_th: string; status: string; reviewed_at: string | null; import_batch_id: string | null; metadata: Record<string, unknown> }

async function createdRows(since = startedAt): Promise<Row[]> {
  const { data } = await db
    .from('products')
    .select('id, name_th, status, reviewed_at, import_batch_id, metadata')
    .in('name_th', [CONFIDENT, UNSURE])
    .gte('created_at', since)
  return (data ?? []) as Row[]
}

test.describe('Import wizard auto-approves categories the model has earned', () => {
  test.setTimeout(180_000)

  test.afterAll(async () => {
    const rows = await createdRows()
    const batchIds = [...new Set(rows.map((r) => r.import_batch_id).filter(Boolean))] as string[]
    if (rows.length) await db.from('products').delete().in('id', rows.map((r) => r.id))
    if (batchIds.length) await db.from('imports').delete().in('id', batchIds)
  })

  test('ตัวที่มั่นใจถูกอนุมัติเอง ตัวที่ไม่มั่นใจรอคน', async ({ page }) => {
    const testStart = new Date().toISOString()
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))
    page.on('console', (msg) => {
      if (msg.type() === 'error' && !msg.text().includes('ERR_NAME_NOT_RESOLVED')) errors.push(msg.text())
    })

    await page.goto('/import')
    await page.getByRole('button', { name: /New Import Batch/ }).click()
    const fileInput = page.locator('#file-upload-input')
    await expect(fileInput).toBeAttached({ timeout: 15000 })
    await fileInput.setInputFiles({
      name: 'e2e_tmp_auto_category.csv',
      mimeType: 'text/csv',
      buffer: Buffer.from(`ชื่อสินค้า,ราคาขาย\n${CONFIDENT},45\n${UNSURE},10\n`, 'utf-8'),
    })

    await page.getByRole('button', { name: /เริ่มประมวลผลวิเคราะห์/ }).click()
    await page.getByRole('button', { name: /นำไปจัดการของซ้ำ/ }).click({ timeout: 60000 })
    await page.getByRole('button', { name: /ดำเนินการต่อ: จัดหมวดหมู่/ }).click({ timeout: 120000 })

    // dev server คอมไพล์ /api/import/commit ตอนถูกเรียกครั้งแรก อาจช้ากว่าครึ่งนาที
    await expect.poll(async () => (await createdRows(testStart)).length, { timeout: 90000 }).toBe(2)

    await expect(page.getByText('ML อนุมัติหมวดเอง 1 รายการ')).toBeVisible({ timeout: 60000 })
    await page.getByRole('button', { name: /สรุปผลและนำเข้าคลังข้อมูล/ }).click()

    await expect
      .poll(async () => (await createdRows(testStart)).find((r) => r.name_th === CONFIDENT)?.status, { timeout: 60000 })
      .toBe('approved')
    const rows = await createdRows(testStart)
    const confident = rows.find((r) => r.name_th === CONFIDENT)!
    const unsure = rows.find((r) => r.name_th === UNSURE)!

    expect(confident.metadata.category_decided_by).toBe('ml_auto')
    expect(confident.reviewed_at).toBeNull()
    expect(unsure.status).toBe('pending_review_category')
    expect(unsure.metadata.category_decided_by).toBeUndefined()

    expect(errors).toEqual([])
  })
})
