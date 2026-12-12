import { test, expect } from '@playwright/test'
import { createClient } from '@supabase/supabase-js'
import { config as loadEnv } from 'dotenv'
import path from 'path'

/**
 * /settings แท็บกฎ Keyword: ปุ่มลบเคยไม่มี onClick — กดแล้วไม่เกิดอะไร
 * ตอนนี้ลบผ่าน /api/keyword-rules/[id] (service role) แล้วแถวต้องหายจากฐานข้อมูลจริง
 *
 * สร้างกฎทดสอบเองแบบปิดใช้งาน (ตัวจัดหมวดไม่หยิบไปใช้ระหว่างเทสต์) แล้วเก็บกวาดตอนจบเผื่อเทสต์ล้ม
 */
loadEnv({ path: path.resolve(__dirname, '..', '.env.local') })
const db = createClient(process.env.SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!)

const runTag = `E2E_TMP_RULE_${Date.now()}`

test.describe('Settings keyword rules', () => {
  let ruleId: string

  test.beforeAll(async () => {
    const { data, error } = await db
      .from('keyword_rules')
      .insert({ code: runTag, name: runTag, keywords: [runTag.toLowerCase()], is_active: false })
      .select('id')
      .single()
    if (error) throw error
    ruleId = data.id
  })

  test.afterAll(async () => {
    await db.from('keyword_rules').delete().eq('code', runTag)
  })

  test('ปุ่มลบกฎ Keyword ลบแถวออกจากฐานข้อมูลจริง', async ({ page }) => {
    await page.goto('/settings')
    await page.getByRole('tab', { name: /กฎคำสำคัญ/ }).click()

    const deleteButton = page.getByRole('button', { name: `ลบกฎคำสำคัญ ${runTag}` })
    await expect(deleteButton).toBeVisible({ timeout: 15000 })

    await deleteButton.click()
    await page.getByTestId('confirm-dialog-accept').click()

    await expect(page.getByText(runTag, { exact: true })).toHaveCount(0)
    const { data } = await db.from('keyword_rules').select('id').eq('id', ruleId)
    expect(data).toEqual([])
  })

  test('ไม่มีปุ่มที่กดแล้วไม่เกิดอะไรเหลืออยู่', async ({ page }) => {
    await page.goto('/settings')
    await expect(page.getByRole('note')).toContainText('ยังไม่ได้ใช้ตอนจัดหมวดสินค้า')

    for (const tab of [/กฎ Regex/, /กฎคำสำคัญ/, /ส่งออก/]) {
      await page.getByRole('tab', { name: tab }).click()
      await expect(page.getByRole('button', { name: /JSON Setup|Add Identifier|Add Keywords|แก้ไขกฎ/i })).toHaveCount(0)
    }
    await expect(page.getByText(/Upload Rule Archive/i)).toHaveCount(0)
  })
})
