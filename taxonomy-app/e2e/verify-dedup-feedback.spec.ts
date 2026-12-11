import { test, expect } from '@playwright/test'
import { createClient } from '@supabase/supabase-js'
import { config as loadEnv } from 'dotenv'
import path from 'path'

/**
 * ด่านตรวจของซ้ำ (Data Quality → Verify): ปุ่ม "ไม่ซ้ำ" / "ทิ้ง" ต้องบันทึกคำตัดสินเป็นคู่
 * ที่คนตรวจแล้วใน similarity_matches ซึ่งเป็นตารางเดียวที่ ML ตรวจซ้ำใช้เรียน
 *
 * สร้างสินค้าทดสอบเองสองตัวที่จับคู่กับสินค้าในสตอก แล้วลบทิ้งตอนจบ (คู่หายตาม FK)
 */
loadEnv({ path: path.resolve(__dirname, '..', '.env.local') })
const db = createClient(process.env.SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!)

const runTag = `E2E_TMP_VERIFY_${Date.now()}`
const seededIds: string[] = []

test.describe('Verify dedup decisions feed ML training', () => {
  let stock: { id: string; name_th: string }

  test.beforeAll(async () => {
    const { data, error } = await db
      .from('products')
      .select('id, name_th')
      .eq('status', 'approved')
      .limit(1)
      .single()
    if (error || !data) throw new Error(`ไม่พบสินค้าในสตอก: ${error?.message}`)
    stock = data

    for (const suffix of ['ไม่ซ้ำ', 'ซ้ำ']) {
      const { data: row, error: insertError } = await db
        .from('products')
        .insert({
          name_th: `${runTag} ${suffix}`,
          status: 'pending_review_dedup',
          metadata: {
            source: 'e2e',
            clean_name: `${runTag} ${suffix}`,
            similarity_score: 0.9,
            duplicate_of: stock.name_th,
            matched_product_id: stock.id,
          },
        })
        .select('id')
        .single()
      if (insertError || !row) throw new Error(`สร้างสินค้าทดสอบไม่ได้: ${insertError?.message}`)
      seededIds.push(row.id)
    }
  })

  test.afterAll(async () => {
    if (seededIds.length) await db.from('products').delete().in('id', seededIds)
  })

  test('กด "ไม่ซ้ำ" และ "ทิ้ง" แล้วได้คู่ที่คนตรวจแล้ว พร้อมสถานะสินค้าที่ถูกต้อง', async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))
    page.on('console', (msg) => {
      if (msg.type() === 'error' && !msg.text().includes('ERR_NAME_NOT_RESOLVED')) errors.push(msg.text())
    })

    await page.goto('/data-quality')
    await page.waitForLoadState('networkidle')
    // คลิกแรกอาจตกก่อน React พร้อมแล้วหายเงียบ (dev server คอมไพล์หน้าตอนเปิดครั้งแรก)
    await expect(async () => {
      await page.getByRole('tab', { name: 'ตรวจหมวดหมู่' }).click()
      await expect(page.getByTestId('tab-verify-category')).toBeVisible({ timeout: 3000 })
    }).toPass({ timeout: 60000 })

    const [keepId, discardId] = seededIds
    await expect(page.getByText(`${runTag} ไม่ซ้ำ`, { exact: true })).toBeVisible({ timeout: 15000 })

    await page.getByRole('button', { name: `ไม่ซ้ำ ไปด่านต่อไป ${runTag} ไม่ซ้ำ` }).click()
    await expect(page.getByText(`${runTag} ไม่ซ้ำ`, { exact: true })).toBeHidden({ timeout: 15000 })

    await page.getByRole('button', { name: `ซ้ำจริง ลบทิ้ง ${runTag} ซ้ำ` }).click()
    await expect(page.getByText(`${runTag} ซ้ำ`, { exact: true })).toBeHidden({ timeout: 15000 })

    const { data: products } = await db.from('products').select('id, status').in('id', seededIds)
    const statusOf = (id: string) => products?.find((p) => p.id === id)?.status
    expect(statusOf(keepId)).toBe('pending_review_category')
    expect(statusOf(discardId)).toBe('rejected')

    const { data: pairs } = await db
      .from('similarity_matches')
      .select('product_a_id, product_b_id, is_duplicate, reviewed, algorithm')
      .in('product_a_id', seededIds)
    const pairOf = (id: string) => pairs?.find((p) => p.product_a_id === id)
    expect(pairOf(keepId)).toMatchObject({ product_b_id: stock.id, is_duplicate: false, reviewed: true })
    expect(pairOf(discardId)).toMatchObject({ product_b_id: stock.id, is_duplicate: true, reviewed: true })

    expect(errors).toEqual([])
  })
})
