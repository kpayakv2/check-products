import { test, expect } from '@playwright/test'

test.describe('Taxonomy Tree Management', () => {
  const createdIds: string[] = []

  test.afterEach(async ({ request }) => {
    for (const id of createdIds.splice(0)) {
      await request.delete(`/api/taxonomy/${id}`).catch(() => {})
    }
  })

  test('สร้าง แก้ไข และลบหมวดหมู่ภาษาไทยบน /taxonomy และตรวจ 375px layout', async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))
    page.on('console', (msg) => {
      if (msg.type() === 'error' && !msg.text().includes('ERR_NAME_NOT_RESOLVED')) {
        errors.push(msg.text())
      }
    })

    const uniqueName = `E2E_TMP_หมวดทดสอบ_${Date.now()}`

    // จับ id ที่สร้างจาก API response เพื่อ cleanup ได้เสมอแม้เทสต์ล้มกลางทาง
    page.on('response', async (res) => {
      if (res.url().includes('/api/taxonomy') && res.request().method() === 'POST' && res.ok()) {
        const json = await res.json().catch(() => null)
        const id = json?.data?.id
        if (typeof id === 'string') createdIds.push(id)
      }
    })

    await page.goto('/taxonomy')
    await expect(page.getByRole('button', { name: /สร้างหมวดหมู่/ })).toBeVisible({ timeout: 15000 })

    // สร้างหมวดหมู่ใหม่
    await page.getByRole('button', { name: /สร้างหมวดหมู่/ }).click()
    await page.locator('#taxonomy-name-th').fill(uniqueName)
    await page.locator('#taxonomy-name-en').fill('E2E Temporary Category')
    await page.locator('#taxonomy-desc').fill('สร้างชั่วคราวสำหรับทดสอบ E2E')
    await page.getByRole('button', { name: /บันทึกหมวดหมู่/ }).click()

    await expect(page.getByRole('heading', { name: uniqueName })).toBeVisible({ timeout: 10000 })

    // แก้ไขหมวดหมู่ที่เพิ่งสร้าง
    await page.getByRole('button', { name: `แก้ไขหมวดหมู่ ${uniqueName}` }).click({ force: true })
    await page.locator('#taxonomy-desc').fill('คำอธิบายที่แก้ไขแล้ว E2E')
    // หลังบันทึก ต้นไม้ต้องอัปเดตอยู่กับที่ ไม่ถูกถอดไปแสดงตัวโหลดเต็มจอแล้วสร้างใหม่
    // (เคยเป็นแบบนั้นทุกครั้ง: บนมือถือเด้งกลับบนสุดของต้นไม้ 134 การ์ด และปุ่มลบที่เทสต์นี้ถืออยู่หลุดจาก DOM)
    const treeBeforeSave = await page.getByTestId('taxonomy-tree').elementHandle()
    await page.getByRole('button', { name: /บันทึกหมวดหมู่/ }).click()

    await expect(page.getByTestId('taxonomy-tree').getByText(/คำอธิบายที่แก้ไขแล้ว E2E/)).toBeVisible({ timeout: 10000 })
    expect(await treeBeforeSave!.evaluate((el) => el.isConnected), 'ต้นไม้ถูกถอดแล้วสร้างใหม่หลังบันทึก').toBe(true)

    // ตรวจ layout 375px ไม่ล้นแนวนอน
    await page.setViewportSize({ width: 375, height: 812 })
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1
    )
    expect(overflow).toBe(false)

    // ลบหมวดหมู่ที่สร้างเองทิ้ง
    await page.setViewportSize({ width: 1280, height: 800 })
    const deleteBtn = page.getByRole('button', { name: `ลบหมวดหมู่ ${uniqueName}` })
    await deleteBtn.scrollIntoViewIfNeeded()
    await deleteBtn.focus()
    const deletePromise = page.waitForResponse(
      (res) => res.url().includes('/api/taxonomy/') && res.request().method() === 'DELETE'
    )
    await deleteBtn.click()
    await page.getByTestId('confirm-dialog-accept').click()
    const deleteRes = await deletePromise
    expect(deleteRes.ok()).toBe(true)

    await expect(page.getByRole('heading', { name: uniqueName })).not.toBeVisible({ timeout: 10000 })
    createdIds.length = 0

    expect(errors).toEqual([])
  })
})
