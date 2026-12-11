import type { Page } from '@playwright/test'

/**
 * จอแคบบางหน้าใช้ <select data-tab-select> แทนแถวแท็บ (ศูนย์ตรวจสอบข้อมูล < 640px:
 * แท็บ 5 อันขึ้น 3 แถวกินจอ ~170px — มติเจ้าของ 11 ธ.ค. 2569 ให้เปลี่ยนเป็นช่องเลือก)
 * แถวแท็บยังอยู่ใน DOM แค่ถูกซ่อน เทสต์จึงต้องเปิดมุมมองผ่านตัวที่มองเห็นอยู่จริง
 */
export const TAB_SELECT = 'select[data-tab-select]'

export interface ViewOpener {
  label: string
  open: () => Promise<void>
}

/** วิธีเปิดทุกมุมมองหลักของหน้า คืน [] ถ้าหน้านี้ไม่มีแท็บ */
export async function viewOpeners(page: Page): Promise<ViewOpener[]> {
  const select = page.locator(TAB_SELECT)
  if (await select.isVisible()) {
    const options = await select.locator('option').evaluateAll((nodes) =>
      nodes.map((node) => ({
        value: (node as HTMLOptionElement).value,
        label: node.textContent?.trim() ?? '',
      }))
    )
    return options.map(({ value, label }) => ({
      label,
      open: async () => {
        await select.selectOption(value)
        await page.waitForLoadState('networkidle')
      },
    }))
  }

  // นับครั้งเดียวตอนเปิดหน้า: แท็บย่อยที่โผล่ทีหลัง (เช่นด่านใน "ตรวจหมวดหมู่") อยู่ท้าย DOM
  // ลำดับ nth ของแท็บหลักจึงไม่เลื่อน
  const tabs = page.locator('[role="tab"]:visible')
  const labels = await tabs.allInnerTexts()
  return labels.map((label, index) => ({
    label: label.trim(),
    open: async () => {
      await tabs.nth(index).click()
      await page.waitForLoadState('networkidle')
    },
  }))
}

/** เปิดแท็บของศูนย์ตรวจสอบข้อมูลตามชื่อ ไม่ว่าจอจะแสดงเป็นแท็บหรือช่องเลือก */
export async function openDataQualityTab(page: Page, name: string): Promise<void> {
  const select = page.locator(TAB_SELECT)
  if (await select.isVisible()) {
    await select.selectOption({ label: name })
  } else {
    await page.getByRole('tab', { name }).click()
  }
}
