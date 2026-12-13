import { test, expect } from '@playwright/test'
import { createClient } from '@supabase/supabase-js'
import { config as loadEnv } from 'dotenv'
import path from 'path'

loadEnv({ path: path.resolve(__dirname, '..', '.env.local') })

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

/**
 * products.category_id เป็น FK แบบ NO ACTION ส่วนหมวดย่อยลบตาม (cascade)
 * ลบหมวดที่มีสินค้าอยู่ในหมวดย่อยจึงถูกฐานข้อมูลปฏิเสธ — เดิมหน้าเว็บขึ้น "Database constraint violation" (500)
 * ตอนนี้ต้องได้ 409 และ toast ที่บอกจำนวนสินค้า (รวมหมวดย่อย) ว่าต้องย้ายออกก่อน
 */
test.describe('Taxonomy delete blocked by products', () => {
  const db = createClient(process.env.SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!)
  const runTag = `E2E_TMP_หมวดมีสินค้า_${Date.now()}`
  const seeded = { parentId: '', productId: '' }

  test.beforeAll(async () => {
    const stamp = Date.now().toString(36).toUpperCase()
    const { data: parent, error: parentError } = await db
      .from('taxonomy_nodes')
      .insert({ code: `E2E-P-${stamp}`, name_th: runTag, level: 0, sort_order: 9999 })
      .select('id')
      .single()
    if (parentError || !parent) throw new Error(`สร้างหมวดทดสอบไม่ได้: ${parentError?.message}`)
    seeded.parentId = parent.id

    const { data: child, error: childError } = await db
      .from('taxonomy_nodes')
      .insert({ code: `E2E-C-${stamp}`, name_th: `${runTag}_ย่อย`, parent_id: parent.id, level: 1 })
      .select('id')
      .single()
    if (childError || !child) throw new Error(`สร้างหมวดย่อยทดสอบไม่ได้: ${childError?.message}`)

    // สินค้าอยู่ในหมวดย่อย ไม่ใช่หมวดที่กดลบ — ข้อความต้องนับรวมหมวดย่อยด้วย
    const { data: product, error: productError } = await db
      .from('products')
      .insert({ name_th: `${runTag}_สินค้า`, category_id: child.id, metadata: { source: 'e2e' } })
      .select('id')
      .single()
    if (productError || !product) throw new Error(`สร้างสินค้าทดสอบไม่ได้: ${productError?.message}`)
    seeded.productId = product.id
  })

  test.afterAll(async () => {
    if (seeded.productId) await db.from('products').delete().eq('id', seeded.productId)
    if (seeded.parentId) await db.from('taxonomy_nodes').delete().eq('id', seeded.parentId)
  })

  test('ลบหมวดที่ยังมีสินค้าในหมวดย่อย → toast บอกจำนวน และหมวดยังอยู่', async ({ page }) => {
    const pageErrors: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))

    await page.goto('/taxonomy')
    const deleteBtn = page.getByRole('button', { name: `ลบหมวดหมู่ ${runTag}`, exact: true })
    await expect(deleteBtn).toBeAttached({ timeout: 15000 })
    await deleteBtn.scrollIntoViewIfNeeded()

    const deletePromise = page.waitForResponse(
      (res) => res.url().includes(`/api/taxonomy/${seeded.parentId}`) && res.request().method() === 'DELETE'
    )
    // คลิกแรกอาจตกก่อน React hydrate แล้วหายเงียบ (dev server คอมไพล์หน้าตอนเปิดครั้งแรก)
    await expect(async () => {
      await deleteBtn.click({ force: true })
      await expect(page.getByTestId('confirm-dialog-accept')).toBeVisible({ timeout: 3000 })
    }).toPass({ timeout: 30000 })
    await page.getByTestId('confirm-dialog-accept').click()

    const deleteRes = await deletePromise
    expect(deleteRes.status()).toBe(409)
    expect(await deleteRes.json()).toMatchObject({ success: false })

    await expect(
      page.getByText('หมวดนี้ยังมีสินค้า 1 รายการ (รวมหมวดย่อย) ย้ายสินค้าออกก่อนจึงจะลบได้')
    ).toBeVisible({ timeout: 10000 })
    await expect(page.getByText('ลบหมวดหมู่เรียบร้อยแล้ว')).toHaveCount(0)

    // ไม่มีอะไรถูกลบ: ทั้งหมวด และสินค้ายังอยู่ที่เดิม
    const { data: stillThere } = await db.from('taxonomy_nodes').select('id').eq('id', seeded.parentId)
    expect(stillThere).toHaveLength(1)
    await expect(page.getByRole('heading', { name: runTag, exact: true })).toBeAttached()

    expect(pageErrors).toEqual([])
  })
})
