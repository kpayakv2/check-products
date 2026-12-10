import { test, expect } from '@playwright/test'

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

      const tabs = page.locator('[role="tab"]')
      const count = Math.max(1, await tabs.count())
      for (let index = 0; index < count; index++) {
        if ((await tabs.count()) > 0) {
          await tabs.nth(index).click()
          await page.waitForLoadState('networkidle')
        }
        const headings = await page.locator('h1').allInnerTexts()
        expect(headings, `${route} แท็บที่ ${index + 1}`).toEqual([title])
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
