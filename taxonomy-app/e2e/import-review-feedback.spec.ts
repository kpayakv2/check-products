import { test, expect } from '@playwright/test'
import { createClient } from '@supabase/supabase-js'
import { config as loadEnv } from 'dotenv'
import path from 'path'

/**
 * Import wizard ขั้นรีวิวของซ้ำ: คนกด "คนละตัว — เป็นของใหม่" ต้องบันทึกคู่ที่คนตรวจแล้ว
 * (is_duplicate false) ลง similarity_matches ให้ ML ตรวจซ้ำเรียน
 *
 * ชื่อ "กาวตราช้าง สีพิเศษ" ตกโซนรีวิว (คล้าย "กาวตราช้าง" ในสตอก ~0.87 และกฎตัวเลขตัดสินไม่ได้)
 * ต้องมี FastAPI ที่ 127.0.0.1:8000 · ลบสินค้าและ batch ที่สร้างทิ้งตอนจบ
 */
loadEnv({ path: path.resolve(__dirname, '..', '.env.local') })
const db = createClient(process.env.SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!)

const NAME = 'กาวตราช้าง สีพิเศษ'
const startedAt = new Date().toISOString()

async function createdRows(since = startedAt) {
  const { data } = await db
    .from('products')
    .select('id, status, import_batch_id')
    .eq('name_th', NAME)
    .gte('created_at', since)
  return data ?? []
}

test.describe('Import review decision feeds ML training', () => {
  test.setTimeout(180_000)

  test.afterAll(async () => {
    const rows = await createdRows()
    const batchIds = [...new Set(rows.map((r) => r.import_batch_id).filter(Boolean))] as string[]
    if (rows.length) await db.from('products').delete().in('id', rows.map((r) => r.id))
    if (batchIds.length) await db.from('imports').delete().in('id', batchIds)
  })

  test('กด "คนละตัว" ในขั้นรีวิวแล้วได้คู่ไม่ซ้ำที่คนตรวจแล้ว', async ({ page }) => {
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
      name: 'e2e_tmp_review.csv',
      mimeType: 'text/csv',
      buffer: Buffer.from(`ชื่อสินค้า,ราคาขาย\n${NAME},25\n`, 'utf-8'),
    })

    await page.getByRole('button', { name: /เริ่มประมวลผลวิเคราะห์/ }).click()
    await page.getByRole('button', { name: /นำไปจัดการของซ้ำ/ }).click({ timeout: 60000 })

    const notDuplicate = page.getByRole('button', { name: /คนละตัว — เป็นของใหม่/ })
    await expect(notDuplicate).toBeVisible({ timeout: 120000 })
    await notDuplicate.click()
    // รอให้หน้าจอนับคำตัดสินก่อน — ปุ่มดำเนินการต่อส่งผลจาก state ที่วาดล่าสุด
    await expect(page.getByText('ตัดสินว่าของใหม่ 1')).toBeVisible()
    await page.getByRole('button', { name: /ดำเนินการต่อ: จัดหมวดหมู่/ }).click()

    // dev server คอมไพล์ /api/import/commit ตอนถูกเรียกครั้งแรก อาจช้ากว่าครึ่งนาที
    await expect.poll(async () => (await createdRows(testStart)).length, { timeout: 90000 }).toBe(1)
    const [product] = await createdRows(testStart)
    expect(product.status).toBe('pending_review_category')

    const { data: pairs } = await db
      .from('similarity_matches')
      .select('is_duplicate, reviewed, match_type, metadata')
      .eq('product_a_id', product.id)
    expect(pairs).toHaveLength(1)
    expect(pairs![0]).toMatchObject({ is_duplicate: false, reviewed: true, match_type: 'import_review' })
    expect((pairs![0].metadata as { labelled_by?: string }).labelled_by).toBe('wizard_review')

    expect(errors).toEqual([])
  })
})
