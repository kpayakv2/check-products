import type { Page } from '@playwright/test'

/**
 * วัดว่าส่วน <main> ของหน้าตอนนี้ใช้ด้วยนิ้วได้ไหม คืนรายการปัญหา (ว่าง = ผ่าน)
 * - ปุ่ม/ลิงก์/ช่องกรอก/slider/แท็บทุกอันอย่างน้อย 44×44px
 * - ไม่มีปุ่มที่โปร่งใสจนมองไม่เห็น (ซ่อนไว้จนกว่าจะเอาเมาส์ชี้ ซึ่งจอสัมผัสไม่มี)
 * - ตัวอักษรไทยไม่เล็กกว่า 14px — 12px วรรณยุกต์กับสระบนล่างอ่านยาก
 * - ข้อความไม่ถูกกรอบที่ overflow ซ่อนอยู่ตัดทิ้ง
 */
export function findTouchProblems(page: Page): Promise<string[]> {
  return page.evaluate(() => {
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
}
