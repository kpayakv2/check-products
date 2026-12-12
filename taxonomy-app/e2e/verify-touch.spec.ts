import { test, expect } from '@playwright/test'
import { createClient } from '@supabase/supabase-js'
import { config as loadEnv } from 'dotenv'
import path from 'path'
import { findTouchProblems } from './support/touch-audit'
import { openDataQualityTab } from './support/tabs'

/**
 * ด่าน 1 (ตรวจของซ้ำ) และด่าน 2 (ตรวจหมวดหมู่) ต้องใช้ด้วยนิ้วได้ที่ 375px
 *
 * คิวจริงมักว่าง การ์ด ช่องกรอกราคา/หน่วย/บาร์โค้ด และ checkbox จึงไม่เคยขึ้นจอตอนวัด
 * (รีวิว PR #31 จับได้ว่าช่องกรอกสูงแค่ราว 41px และ checkbox 16px)
 * จึงสร้างสินค้าทดสอบเข้าคิวละหนึ่งตัว ดูอย่างเดียว ไม่กดตัดสิน แล้วลบทิ้งตอนจบ
 */
loadEnv({ path: path.resolve(__dirname, '..', '.env.local') })
const db = createClient(process.env.SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!)

const runTag = `E2E_TMP_TOUCH_${Date.now()}`
const seededIds: string[] = []

test.describe('ด่านตรวจใช้ด้วยนิ้วได้ที่ 375px', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true, isMobile: true })

  test.beforeAll(async () => {
    const { data: stock, error } = await db
      .from('products')
      .select('id, name_th')
      .eq('status', 'approved')
      .limit(1)
      .single()
    if (error || !stock) throw new Error(`ไม่พบสินค้าในสตอก: ${error?.message}`)

    const rows = [
      {
        name_th: `${runTag} ด่าน1`,
        status: 'pending_review_dedup',
        metadata: {
          source: 'e2e',
          clean_name: `${runTag} ด่าน1`,
          similarity_score: 0.9,
          duplicate_of: stock.name_th,
          matched_product_id: stock.id,
        },
      },
      {
        name_th: `${runTag} ด่าน2`,
        status: 'pending_review_category',
        metadata: { source: 'e2e', clean_name: `${runTag} ด่าน2`, suggested_category: 'เครื่องเขียน' },
      },
    ]
    for (const row of rows) {
      const { data, error: insertError } = await db.from('products').insert(row).select('id').single()
      if (insertError || !data) throw new Error(`สร้างสินค้าทดสอบไม่ได้: ${insertError?.message}`)
      seededIds.push(data.id)
    }
  })

  test.afterAll(async () => {
    if (seededIds.length) await db.from('products').delete().in('id', seededIds)
  })

  test('การ์ดในด่าน 1 และด่าน 2 ไม่มีปุ่ม/ช่องกรอกเล็ก ไม่มีตัวอักษรไทยเล็ก และไม่ล้นจอ', async ({ page }) => {
    await page.goto('/data-quality')
    await page.waitForLoadState('networkidle')
    // คลิกแรกอาจตกก่อน React พร้อมแล้วหายเงียบ (dev server คอมไพล์หน้าตอนเปิดครั้งแรก)
    await expect(async () => {
      await openDataQualityTab(page, 'ตรวจหมวดหมู่')
      await expect(page.getByTestId('tab-verify-category')).toBeVisible({ timeout: 3000 })
    }).toPass({ timeout: 60000 })

    const stages = page.locator('[role="tablist"][aria-label="ด่านการตรวจสอบข้อมูล"] [role="tab"]')
    for (const [index, suffix] of [[0, 'ด่าน1'], [1, 'ด่าน2']] as const) {
      await test.step(suffix, async () => {
        await stages.nth(index).click()
        const name = page.getByText(`${runTag} ${suffix}`, { exact: true })
        await expect(name).toBeVisible({ timeout: 15000 })
        await page.waitForTimeout(800)

        expect(await findTouchProblems(page)).toEqual([])

        // ทุกอย่างในการ์ดต้องอยู่ในจอ ไม่ต้องปัดแนวนอน
        const overflow = await name.evaluate((el) => {
          let card: Element | null = el
          while (card && !card.className.toString().includes('rounded-[32px]')) card = card.parentElement
          return [...(card ?? el).querySelectorAll('*')]
            .filter((child) => child.getBoundingClientRect().right > window.innerWidth + 1)
            .map((child) => `${child.tagName.toLowerCase()} "${(child as HTMLElement).innerText?.trim().slice(0, 30) ?? ''}"`)
        })
        expect(overflow).toEqual([])
      })
    }
  })
})
