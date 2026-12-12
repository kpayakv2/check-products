import { test, expect } from '@playwright/test'
import { findTouchProblems } from './support/touch-audit'

/**
 * หน้าตรวจซ้ำในสตอก (Data Quality → เช็คข้อมูลซ้ำ) — ตั๋ว 02
 *
 * อ่านอย่างเดียว: กดสแกนแล้วดูหน้าสรุปเท่านั้น ไม่กดรวมหรือเก็บคู่ใดๆ
 * (การสแกนไม่เขียน DB — ผลอยู่ในหน่วยความจำของ FastAPI)
 *
 * ต้องมี FastAPI รันที่ 127.0.0.1:8000 และสินค้า approved ในสตอก
 * การสแกนทั้งสตอกใช้เวลาราว 40 วินาที
 */
test.describe('Dedup scan preview', () => {
  test.setTimeout(180_000)

  test.beforeEach(async ({ page }) => {
    await page.goto('/data-quality')
    await page.waitForLoadState('networkidle')
    await page.getByRole('button', { name: /เริ่มการสแกนหาของซ้ำเชิงลึก/ }).click()
    await expect(page.getByText(/รายงานการสแกนคลังสินค้า/)).toBeVisible({ timeout: 150_000 })
  })

  test('บอกว่าแสดงกี่คู่จากทั้งหมด และคัดอะไรออกไปเท่าไร', async ({ page }) => {
    const summary = page.getByRole('status').filter({ hasText: 'แสดง' })
    await expect(summary).toContainText(/แสดง [\d,]+ จาก [\d,]+ คู่/)
    await expect(summary).toContainText(/ถึงเกณฑ์ [\d,]+ คู่/)
    await expect(summary).toContainText(/คนหรือกฎตัดสินแล้ว [\d,]+ คู่/)
    await expect(summary).toContainText(/ML เดาว่าคนละชิ้น [\d,]+ คู่/)
  })

  test('แสดงป้าย ML โดยไม่ซ่อนคู่ และเรียงตามคะแนนความคล้ายจากมากไปน้อย', async ({ page }) => {
    const labels = await page.locator('tbody tr td:nth-child(4) span:first-child').allInnerTexts()
    expect(labels.length).toBeGreaterThan(0)
    expect(labels.every(text => text.includes('อาจซ้ำกัน') || text.includes('อาจแตกต่าง'))).toBe(true)

    const scoresText = await page.locator('tbody tr td:nth-child(3) span').allInnerTexts()
    const scores = scoresText.map(t => parseFloat(t.replace('%', '')))
    // DUPLICATE pairs (if any) precede non-DUPLICATE pairs; within each tier similarity is non-increasing
    const drops = scores.filter((s, i) => i > 0 && s > scores[i - 1] + 0.05)
    expect(drops.length).toBeLessThanOrEqual(1)
  })

  test('ไม่มีแถบเลื่อนแนวนอนที่ 375px', async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 812 })
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    expect(overflow).toBeLessThanOrEqual(0)
  })
})

/**
 * มือถือ 375px จอสัมผัส (มติเจ้าของ 11 ธ.ค. 2569: ศูนย์ตรวจข้อมูลต้องใช้ด้วยนิ้วได้)
 * ตาราง 5 คอลัมน์บีบลงจอแคบไม่ได้ จึงแสดงคู่ซ้ำเป็นการ์ดแทน
 * อ่านอย่างเดียวเหมือนข้างบน: เข้าหน้าตัดสินรายคู่ (ขั้น 4) แต่ไม่กดตัดสินคู่ใด
 */
test.describe('Dedup scan บนมือถือ', () => {
  test.setTimeout(240_000)
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true, isMobile: true })

  test('คู่ซ้ำแสดงเป็นการ์ด และทั้งหน้าสรุปกับหน้าตัดสินรายคู่ใช้ด้วยนิ้วได้', async ({ page }) => {
    await page.goto('/data-quality')
    await page.waitForLoadState('networkidle')
    await page.getByRole('button', { name: /เริ่มการสแกนหาของซ้ำเชิงลึก/ }).click()
    await expect(page.getByText(/รายงานการสแกนคลังสินค้า/)).toBeVisible({ timeout: 150_000 })

    await test.step('หน้าสรุป: การ์ดแทนตาราง', async () => {
      await expect(page.locator('table')).toBeHidden()
      const cards = page.getByTestId(/^dedup-pair-card-/)
      expect(await cards.count()).toBeGreaterThan(0)
      const first = cards.first()
      await expect(first).toContainText(/อาจซ้ำกัน|อาจแตกต่าง/)
      await expect(first).toContainText(/\d+\.\d%/)
      await page.waitForTimeout(800)
      expect(await findTouchProblems(page)).toEqual([])
    })

    await test.step('หน้าตัดสินรายคู่', async () => {
      await page.getByRole('button', { name: /เริ่มตรวจทีละคู่/ }).click()
      await expect(page.getByText(/\d+ \/ [\d,]+ คู่/)).toBeVisible()
      await page.waitForTimeout(1000)
      expect(await findTouchProblems(page)).toEqual([])
    })
  })
})
