import { test, expect } from '@playwright/test'
import { findTouchProblems } from './support/touch-audit'
import { viewOpeners } from './support/tabs'

/**
 * ฟอนต์เดียวทั้งแอป: IBM Plex Sans Thai ผ่าน next/font (ไฟล์อยู่ในแอปเอง ไม่ดึงจาก Google ตอนเปิดหน้า)
 *
 * เดิมโหลด 4 ฟอนต์ซ้อนกัน — <body> ใช้ Inter ซึ่งไม่มีตัวไทย ข้อความไทยนอก .thai-text
 * จึงตกไปใช้ฟอนต์ของเครื่อง (ต่างกันทุกเครื่อง) ส่วน .thai-text เป็น IBM Plex ที่ @import จาก Google
 */
test.describe('ระบบฟอนต์', () => {
  test('ข้อความไทยทุกจุดใช้ IBM Plex Sans Thai ที่แอปโหลดเอง', async ({ page }) => {
    const googleFontRequests: string[] = []
    page.on('request', (req) => {
      if (/fonts\.(googleapis|gstatic)\.com/.test(req.url())) googleFontRequests.push(req.url())
    })

    await page.goto('/products')
    await expect(page.locator('h1')).toBeVisible({ timeout: 20000 })

    const families = await page.evaluate(() => {
      const pick = (el: Element | null) => (el ? getComputedStyle(el).fontFamily : 'missing')
      return {
        body: pick(document.body),
        heading: pick(document.querySelector('h1')),
        thaiText: pick(document.querySelector('.thai-text')),
        button: pick(document.querySelector('main button'))
      }
    })

    for (const [where, family] of Object.entries(families)) {
      expect(family, where).toMatch(/IBM_Plex_Sans_Thai|IBM Plex Sans Thai/)
      expect(family, where).not.toMatch(/Inter|Outfit|Noto/)
    }
    expect(googleFontRequests).toEqual([])
  })

  // IBM Plex กว้างกว่า Inter: ตัวเลขที่เคยพอดีช่อง ("3,058", "94.03%") อาจล้นหรือโดนตัดบนจอคอม
  for (const route of ['/', '/products', '/data-quality', '/taxonomy', '/ai-brain', '/import', '/settings']) {
    test(`ข้อความและตัวเลขไม่ล้นกรอบที่ 1280px › ${route}`, async ({ page }) => {
      test.setTimeout(90_000)
      await page.setViewportSize({ width: 1280, height: 800 })
      await page.goto(route)
      await page.waitForLoadState('networkidle')
      // หน้าแสดงตัวโหลดเต็มจอก่อน — รอให้หัวข้อหน้าขึ้นแล้วให้ตัวเลขโหลดเสร็จ
      await expect(page.locator('h1').first()).toBeVisible({ timeout: 20_000 })
      await page.waitForTimeout(2000)
      const problems: string[] = []
      const views = await viewOpeners(page)
      for (const view of views.length ? views : [{ label: '', open: async () => {} }]) {
        await view.open()
        await page.waitForTimeout(1500)
        for (const p of await findTouchProblems(page)) {
          if (/ล้นกรอบ|โดนตัด|ตัวเลขถูกตัด/.test(p)) problems.push(`${view.label}: ${p}`)
        }
      }
      expect(problems).toEqual([])
    })
  }

  // พื้นกระจกฝ้า (โปร่ง + backdrop-blur) อ่านตัวหนังสือยากเมื่อมีอะไรอยู่ข้างหลัง และหน่วงเครื่องเก่า
  // เบลอได้เฉพาะฉากหลังของหน้าต่างป๊อปอัป/เมนูที่เปิดทับหน้า (fixed inset-0)
  for (const route of ['/', '/products', '/data-quality', '/taxonomy', '/ai-brain', '/import', '/settings']) {
    test(`พื้นทึบ ไม่มีกระจกฝ้า › ${route}`, async ({ page }) => {
      await page.goto(route)
      await expect(page.locator('h1').first()).toBeVisible({ timeout: 20_000 })
      await page.waitForTimeout(1500)
      const glassy = await page.evaluate(() =>
        [...document.querySelectorAll('body *')]
          .filter(el => {
            const s = getComputedStyle(el)
            if (s.backdropFilter === 'none' || s.backdropFilter === '') return false
            return !(s.position === 'fixed' && el.getBoundingClientRect().width >= window.innerWidth - 1)
          })
          .map(el => `${el.tagName.toLowerCase()}.${String((el as HTMLElement).className).split(' ').slice(0, 4).join('.')}`)
      )
      expect(glassy).toEqual([])
    })
  }
})
