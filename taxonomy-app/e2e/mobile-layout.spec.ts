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

    const top = page.locator('[role="tablist"][aria-label="เมนูศูนย์ตรวจสอบคุณภาพข้อมูล"] [role="tab"]')
    const problems: string[] = []
    for (let i = 0; i < (await top.count()); i++) {
      await top.nth(i).click()
      await page.waitForLoadState('networkidle')
      const sub = page.locator('[role="tablist"][aria-label="ด่านการตรวจสอบข้อมูล"] [role="tab"]')
      const subCount = await sub.count()
      for (let j = 0; j < Math.max(1, subCount); j++) {
        if (subCount) {
          await sub.nth(j).click()
          await page.waitForLoadState('networkidle')
        }
        // รอให้ภาพเคลื่อนไหวตอนเปิดแท็บจบ ไม่งั้นจะวัดเจอ opacity กลางทาง
        await page.waitForTimeout(800)
        const label = `${(await top.nth(i).innerText()).trim()}${subCount ? ' / ' + (await sub.nth(j).innerText()).trim() : ''}`
        const found = await page.evaluate(() => {
          const main = document.querySelector('main')!
          const shown = (el: Element) => {
            const r = el.getBoundingClientRect()
            const s = getComputedStyle(el)
            return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'
          }
          const name = (el: Element) =>
            (el.getAttribute('aria-label') || (el as HTMLElement).innerText || el.getAttribute('type') || el.tagName)
              .trim().replace(/\s+/g, ' ').slice(0, 30)
          const out: string[] = []
          for (const el of main.querySelectorAll('button, a[href], select, input, textarea, [role="tab"]')) {
            if (!shown(el)) continue
            const r = el.getBoundingClientRect()
            if (r.width < 44 || r.height < 44) out.push(`ปุ่มเล็ก ${Math.round(r.width)}×${Math.round(r.height)} "${name(el)}"`)
            for (let e: Element | null = el; e; e = e.parentElement) {
              if (parseFloat(getComputedStyle(e).opacity) === 0) { out.push(`ปุ่มมองไม่เห็น "${name(el)}"`); break }
            }
          }
          for (const el of main.querySelectorAll('*')) {
            if (!shown(el)) continue
            const text = [...el.childNodes].filter((c) => c.nodeType === 3).map((c) => c.textContent || '').join('').trim()
            if (!text) continue
            if (/[฀-๿]/.test(text) && parseFloat(getComputedStyle(el).fontSize) < 14) {
              out.push(`ตัวอักษรไทย ${getComputedStyle(el).fontSize} "${text.slice(0, 30)}"`)
            }
            const r = el.getBoundingClientRect()
            for (let p = el.parentElement; p && p !== main; p = p.parentElement) {
              if (/hidden|clip/.test(getComputedStyle(p).overflowX)) {
                const pr = p.getBoundingClientRect()
                if (r.right > pr.right + 1 || r.left < pr.left - 1) { out.push(`ข้อความโดนตัด "${text.slice(0, 30)}"`); break }
              }
            }
          }
          return out
        })
        problems.push(...found.map((f) => `${label}: ${f}`))
      }
    }
    expect(problems).toEqual([])
  })
})
