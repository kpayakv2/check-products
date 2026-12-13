import { test, expect } from '@playwright/test'

/**
 * การ์ดบนหน้า /import ต้องพาไปที่ของจริง ไม่ใช่แค่มี hover
 * (เดิมมีการ์ด "ไฟล์ที่เคยอัปโหลด / แม่แบบไฟล์ CSV / นำเข้าแบบเร็ว" ที่กดแล้วไม่เกิดอะไร)
 * เทสต์นี้อ่านอย่างเดียว ไม่เขียนฐานข้อมูล
 */
test.describe('หน้า /import — การ์ดทางลัด', () => {
  test('การ์ดไฟล์ที่เคยอัปโหลดเปิด wizard ที่โหมดเลือกไฟล์เดิม', async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))

    await page.goto('/import')
    await page.getByTestId('storage-import-card').click()

    await expect(page.getByRole('radio', { name: /ใช้ไฟล์ที่เคยอัปโหลดไว้/ })).toHaveAttribute('aria-checked', 'true', {
      timeout: 15000,
    })
    await expect(page.getByRole('radio', { name: /อัปโหลดไฟล์ใหม่จากเครื่อง/ })).toHaveAttribute('aria-checked', 'false')
    expect(errors).toEqual([])
  })

  test('ไม่มีการ์ดที่ไม่มีของจริงรองรับ', async ({ page }) => {
    await page.goto('/import')
    await expect(page.getByTestId('new-import-card')).toBeVisible()

    await expect(page.getByText('แม่แบบไฟล์ CSV')).toHaveCount(0)
    await expect(page.getByText('นำเข้าแบบเร็ว')).toHaveCount(0)
  })
})
