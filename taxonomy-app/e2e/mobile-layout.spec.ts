import { test, expect } from '@playwright/test'
import { findTouchProblems } from './support/touch-audit'
import { viewOpeners } from './support/tabs'

/**
 * โครงหน้าบนมือถือ (375px) — อ่านอย่างเดียว ไม่แตะฐานข้อมูล
 *
 * ที่มา: ตรวจหน้าจอจริงที่ 375px เมื่อ 11 ธ.ค. 2569 เจอว่า
 * - ปุ่ม ☰ ที่ลอยอยู่มุมซ้ายบนทับชื่อหน้าทุกหน้า (เหลือให้อ่านแค่ "บอร์ด")
 * - 6 จาก 7 หน้าขึ้นชื่อ "แดชบอร์ด" เพราะไม่ได้ส่ง title ให้ Header
 * - ขอบ main 40px ต่อข้าง กินจอ 80 จาก 375px
 */

const PAGES: Array<{ route: string; title: string }> = [
  { route: '/', title: 'แดชบอร์ด' },
  { route: '/products', title: 'คลังสินค้า' },
  { route: '/taxonomy', title: 'โครงสร้างหมวดหมู่' },
  { route: '/data-quality', title: 'ศูนย์ตรวจสอบข้อมูล' },
  { route: '/ai-brain', title: 'สมองกล AI' },
  { route: '/import', title: 'นำเข้าข้อมูล' },
  { route: '/settings', title: 'ตั้งค่า' },
]

test.describe('โครงหน้าบนมือถือ 375px', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true })

  for (const { route, title } of PAGES) {
    test(route, async ({ page }) => {
      await page.goto(route)
      await page.waitForLoadState('networkidle')
      // บางหน้า (เช่น /ai-brain) แสดงหน้าจอโหลดที่ไม่มี <main> จนกว่า FastAPI จะตอบ
      await page.locator('main').first().waitFor({ timeout: 30000 })

      const heading = page.locator('header h1')
      await expect(heading).toHaveText(title)

      const layout = await page.evaluate(() => {
        const box = (el: Element | null) => el?.getBoundingClientRect() ?? null
        const menu = box(document.querySelector('button[aria-label="เปิดเมนูนำทาง"]'))
        const h1 = box(document.querySelector('header h1'))
        const main = document.querySelector('main')
        const style = main ? getComputedStyle(main) : null
        return {
          overlap: !!(menu && h1 && menu.right > h1.left && menu.left < h1.right && menu.bottom > h1.top && menu.top < h1.bottom),
          menuSize: menu ? [Math.round(menu.width), Math.round(menu.height)] : null,
          mainPadding: style ? [parseFloat(style.paddingLeft), parseFloat(style.paddingRight)] : null,
        }
      })

      expect(layout.overlap, 'ปุ่มเมนูทับชื่อหน้า').toBe(false)
      expect(layout.menuSize, 'ปุ่มเมนูต้องกดด้วยนิ้วได้ (≥44px)').not.toBeNull()
      expect(Math.min(...layout.menuSize!)).toBeGreaterThanOrEqual(44)
      expect(layout.mainPadding, 'ไม่เจอ <main>').not.toBeNull()
      expect(Math.max(...layout.mainPadding!), 'ขอบ main บนมือถือไม่ควรเกิน 16px').toBeLessThanOrEqual(16)
    })
  }
})

/**
 * ทุกหน้าเคยมีหัวข้อโฆษณาเป็น <h1> ซ้อนใต้ชื่อหน้าอีก 1–3 อัน (เช่น "TAXONOMY MASTER",
 * "CATALOG AUDIT & RESOLUTION") กินจอแรกบนมือถือจนไม่เห็นข้อมูล และทำให้หน้าเดียวมี h1 หลายอัน
 * เจ้าของตัดสิน 11 ธ.ค. 2569: ตัดออกทุกจอ เหลือชื่อหน้าในแถบหัวอันเดียว
 */
test.describe('หัวข้อหลักมีอันเดียวต่อมุมมอง', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true })

  for (const { route, title } of PAGES) {
    test(route, async ({ page }) => {
      await page.goto(route)
      await page.waitForLoadState('networkidle')
      await page.locator('main').first().waitFor({ timeout: 30000 })

      const views = await viewOpeners(page)
      for (const view of views.length ? views : [{ label: '', open: async () => {} }]) {
        await view.open()
        const headings = await page.locator('h1').allInnerTexts()
        expect(headings, `${route} ${view.label}`).toEqual([title])
      }
    })
  }
})

/** แท็บต้องเห็นครบบนจอแคบ ไม่ซ่อนไว้หลังการปัดที่ไม่มีอะไรบอก */
test.describe('แท็บเห็นครบที่ 375px', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true })

  for (const route of ['/data-quality', '/taxonomy', '/settings']) {
    test(route, async ({ page }) => {
      await page.goto(route)
      await page.waitForLoadState('networkidle')
      const offscreen = await page.locator('[role="tab"]').evaluateAll((tabs) =>
        tabs
          .filter((tab) => {
            const r = tab.getBoundingClientRect()
            return r.left < 0 || r.right > window.innerWidth
          })
          .map((tab) => (tab as HTMLElement).innerText.trim())
      )
      expect(offscreen, 'แท็บที่ล้นออกนอกจอ').toEqual([])
    })
  }
})

/**
 * ศูนย์ตรวจสอบข้อมูลต้องใช้ด้วยนิ้วบนมือถือได้จริง (มติเจ้าของ 11 ธ.ค. 2569)
 * ตรวจทุกแท็บ และทุกด่านย่อยในแท็บตรวจหมวดหมู่ ที่ 375px บนจอสัมผัส
 * - ปุ่ม/ช่องกรอก/slider ทุกอันอย่างน้อย 44×44px
 * - ไม่มีปุ่มที่โปร่งใสจนมองไม่เห็น (เคยซ่อนไว้จนกว่าจะเอาเมาส์ชี้ ซึ่งจอสัมผัสไม่มี)
 * - ตัวอักษรไทยไม่เล็กกว่า 14px — 12px วรรณยุกต์กับสระบนล่างอ่านยาก
 * - ข้อความไม่ถูกกรอบตัดทิ้ง (แถบขั้นตอน 1–5 เคยโดนตัดขั้นที่ 5)
 */
test.describe('ศูนย์ตรวจสอบข้อมูลใช้ด้วยนิ้วได้', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true, isMobile: true })

  test('/data-quality ทุกแท็บ', async ({ page }) => {
    test.setTimeout(180000)
    await page.goto('/data-quality')
    await page.waitForLoadState('networkidle')

    const top = await viewOpeners(page)
    expect(top.length, 'ต้องเปิดได้ครบ 5 ส่วนงาน').toBe(5)
    const problems: string[] = []
    for (const view of top) {
      await view.open()
      const sub = page.locator('[role="tablist"][aria-label="ด่านการตรวจสอบข้อมูล"] [role="tab"]')
      const subCount = await sub.count()
      for (let j = 0; j < Math.max(1, subCount); j++) {
        if (subCount) {
          await sub.nth(j).click()
          await page.waitForLoadState('networkidle')
        }
        // รอให้ภาพเคลื่อนไหวตอนเปิดแท็บจบ ไม่งั้นจะวัดเจอ opacity กลางทาง
        await page.waitForTimeout(800)
        const label = `${view.label}${subCount ? ' / ' + (await sub.nth(j).innerText()).trim() : ''}`
        const found = await findTouchProblems(page)
        problems.push(...found.map((f) => `${label}: ${f}`))
      }
    }
    expect(problems).toEqual([])
  })
})

/**
 * แถบหัว + แท็บของศูนย์ตรวจสอบข้อมูลเคยกินจอ 271 จาก 812px บนมือถือ (หัว 89px + แท็บ 5 อันขึ้น 3 แถว)
 * เหลือที่ให้ทำงานแค่ 2 ใน 3 ของจอ มติเจ้าของ 11 ธ.ค. 2569: จอ < 640px ใช้ช่องเลือกแถวเดียวแทนแท็บ
 */
test.describe('ศูนย์ตรวจสอบข้อมูลเหลือที่ให้ทำงานบนมือถือ', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true, isMobile: true })

  test('ส่วนหัวไม่เกิน 140px และช่องเลือกเปิดได้ทุกส่วนงาน', async ({ page }) => {
    await page.goto('/data-quality')
    await page.waitForLoadState('networkidle')

    const select = page.getByRole('combobox', { name: 'เลือกส่วนงาน' })
    await expect(select).toBeVisible()
    await expect(page.getByRole('tablist', { name: 'เมนูศูนย์ตรวจสอบคุณภาพข้อมูล' })).toBeHidden()

    const panelTop = await page.locator('main[role="tabpanel"]').evaluate((el) => el.getBoundingClientRect().top)
    expect(panelTop, 'เนื้อหาต้องเริ่มภายใน 140px จากขอบบน').toBeLessThanOrEqual(140)

    // dev server คอมไพล์หน้าตอนเปิดครั้งแรก การเลือกครั้งแรกอาจตกก่อน React พร้อม
    await expect(async () => {
      await select.selectOption({ label: 'ตรวจหมวดหมู่' })
      await expect(page.getByTestId('tab-verify-category')).toBeVisible({ timeout: 3000 })
    }).toPass({ timeout: 60000 })
    await expect(page.locator('main[role="tabpanel"]')).toHaveAttribute('id', 'tabpanel-verify')

    await select.selectOption({ label: 'ส่งออก POS' })
    await expect(page.locator('main[role="tabpanel"]')).toHaveAttribute('id', 'tabpanel-posexport')
  })

  test('จอ ≥640px ยังเป็นแถวแท็บ', async ({ page }) => {
    await page.setViewportSize({ width: 768, height: 1024 })
    await page.goto('/data-quality')
    await page.waitForLoadState('networkidle')
    await expect(page.getByRole('tablist', { name: 'เมนูศูนย์ตรวจสอบคุณภาพข้อมูล' })).toBeVisible()
    await expect(page.getByRole('combobox', { name: 'เลือกส่วนงาน' })).toBeHidden()
  })
})

/**
 * ต้นไม้หมวดหมู่ที่ 375px (วัด 12 ธ.ค. 2569): ปุ่มแก้ไข/ลบทุกอันหลุดไปอยู่ที่ x=403–447 กดไม่ได้เลย
 * ชื่อหมวดโดนบีบเหลือ 72–88px แล้วถูกการ์ดตัด — กรอบ p-12 + เยื้องชั้นละ 88px + การ์ดไม่ยอมตัดบรรทัด
 * อ่านอย่างเดียว ไม่แตะฐานข้อมูล
 */
test.describe('ต้นไม้หมวดหมู่ใช้ด้วยนิ้วได้ที่ 375px', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true, isMobile: true })

  test('/taxonomy ทุกการ์ดในต้นไม้', async ({ page }) => {
    await page.goto('/taxonomy')
    await page.waitForLoadState('networkidle')
    const tree = page.getByTestId('taxonomy-tree')
    await expect(tree).toBeVisible({ timeout: 30000 })
    // การ์ดเลื่อนเข้ามาจากซ้ายทีละใบ (framer-motion) รอให้จบก่อนวัด
    await page.waitForTimeout(1500)

    const problems = await findTouchProblems(page, '[data-testid="taxonomy-tree"]')
    expect(problems).toEqual([])
  })
})

/**
 * หน้าอื่นนอกศูนย์ตรวจสอบข้อมูลต้องใช้ด้วยนิ้วได้เหมือนกัน (งานข้อ 3, 12 ธ.ค. 2569)
 * วัดก่อนแก้: /settings กฎ Keyword 1,188 ปัญหา (ปุ่มแก้ไข/ลบหลุดจอทุกแถว), /taxonomy คำพ้อง 448,
 * /products 412 (ตารางโดนตัด), /, /ai-brain, /import ตัวอักษรไทย 12px
 * อ่านอย่างเดียว: เปิดหน้าและสลับแท็บเท่านั้น
 */
test.describe('ทุกหน้าใช้ด้วยนิ้วได้ที่ 375px', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true, isMobile: true })

  for (const route of ['/', '/products', '/taxonomy', '/ai-brain', '/import', '/settings']) {
    test(route, async ({ page }) => {
      test.setTimeout(120000)
      await page.goto(route)
      await page.waitForLoadState('networkidle')
      await page.locator('main').first().waitFor({ timeout: 30000 })

      const views = await viewOpeners(page)
      const problems: string[] = []
      for (const view of views.length ? views : [{ label: '', open: async () => {} }]) {
        await view.open()
        // การ์ด/แถวหลายหน้าเลื่อนเข้ามาด้วย framer-motion รอให้จบก่อนวัด
        await page.waitForTimeout(1500)
        problems.push(...(await findTouchProblems(page)).map((p) => `${view.label}: ${p}`))
      }
      expect(problems).toEqual([])
    })
  }
})
