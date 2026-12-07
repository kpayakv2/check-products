import { test, expect } from '@playwright/test'

test.describe('Import Wizard to Verify & POS Export Workflow', () => {
  test('หน้า /import จับคู่คอลัมน์ราคาขาย ราคาทุน บาร์โค้ด หน่วยนับ จาก CSV และรองรับไฟล์ .xlsx', async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))
    page.on('console', (msg) => {
      if (msg.type() === 'error' && !msg.text().includes('ERR_NAME_NOT_RESOLVED')) {
        errors.push(msg.text())
      }
    })

    await page.goto('/import')
    await page.getByRole('button', { name: /New Import Batch/ }).click()
    const fileInput = page.locator('#file-upload-input')
    await expect(fileInput).toBeAttached({ timeout: 15000 })
    await expect(fileInput).toHaveAttribute('accept', /\.xlsx/)

    const csvContent =
      'ชื่อสินค้า,บาร์โค้ด,ราคาขาย,ราคาทุน,หน่วยนับ\n' +
      `E2E_TMP_กาแฟกระป๋อง_${Date.now()},8850001234567,20,14,กระป๋อง\n`

    await fileInput.setInputFiles({
      name: 'e2e_tmp_import.csv',
      mimeType: 'text/csv',
      buffer: Buffer.from(csvContent, 'utf-8'),
    })

    // ตรวจการ auto-detect ทั้ง 5 ฟิลด์ใน ColumnMappingStep
    await expect(page.getByText('พร้อมประมวลผล')).toBeVisible({ timeout: 10000 })
    const selects = page.locator('select')
    await expect(selects.nth(0)).toHaveValue('ชื่อสินค้า')
    await expect(selects.nth(1)).toHaveValue('ราคาขาย')
    await expect(selects.nth(2)).toHaveValue('ราคาทุน')
    await expect(selects.nth(3)).toHaveValue('บาร์โค้ด')
    await expect(selects.nth(5)).toHaveValue('หน่วยนับ')

    // ตรวจ layout 375px ไม่ล้นแนวนอน
    await page.setViewportSize({ width: 375, height: 812 })
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1
    )
    expect(overflow).toBe(false)
    expect(errors).toEqual([])
  })

  test('หน้า /data-quality เปิดแท็บ Verify และ POS Export ได้โดยไม่มี console error และไม่ล้นที่ 375px', async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))
    page.on('console', (msg) => {
      if (msg.type() === 'error' && !msg.text().includes('ERR_NAME_NOT_RESOLVED')) {
        errors.push(msg.text())
      }
    })

    await page.goto('/data-quality')

    // เปิดแท็บ Verify
    await page.getByRole('tab', { name: /Verify/ }).click()
    await expect(page.getByText('Verification Center')).toBeVisible({ timeout: 10000 })
    await expect(page.getByTestId('tab-verify-category')).toBeVisible()

    // เปิดแท็บ ส่งออก POS
    await page.getByTestId('tab-pos-export').click()
    await expect(page.getByRole('tabpanel')).toBeVisible({ timeout: 10000 })

    // ตรวจ layout 375px ไม่ล้นแนวนอน
    await page.setViewportSize({ width: 375, height: 812 })
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1
    )
    expect(overflow).toBe(false)
    expect(errors).toEqual([])
  })
})
