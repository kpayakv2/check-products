import type { Page } from '@playwright/test'

/**
 * วัดว่าส่วน <main> ของหน้าตอนนี้ (หรือส่วนที่ `root` ชี้) ใช้ด้วยนิ้วได้ไหม คืนรายการปัญหา (ว่าง = ผ่าน)
 * - ปุ่ม/ลิงก์/ช่องกรอก/slider/แท็บทุกอันอย่างน้อย 44×44px และอยู่ในจอ
 *   (ปุ่มแก้ไข/ลบในต้นไม้หมวดหมู่เคยหลุดไปอยู่ที่ x=403–447 บนจอกว้าง 375 — กดไม่ได้เลย)
 *   (checkbox/radio ที่อยู่ใน <label> วัดที่ label เพราะแตะตรงไหนของ label ก็ติ๊กได้)
 * - ไม่มีปุ่มที่โปร่งใสจนมองไม่เห็น (ซ่อนไว้จนกว่าจะเอาเมาส์ชี้ ซึ่งจอสัมผัสไม่มี)
 * - ตัวอักษรไทยไม่เล็กกว่า 14px — 12px วรรณยุกต์กับสระบนล่างอ่านยาก
 * - ข้อความไม่ล้นกรอบของตัวเอง ไม่ถูกกรอบที่ overflow ซ่อนอยู่ตัดทิ้ง และตัวเลขไม่ถูก truncate เป็น "..."
 */
export function findTouchProblems(page: Page, root = 'main'): Promise<string[]> {
  return page.evaluate((rootSelector) => {
    const main = document.querySelector(rootSelector)!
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
      const isToggle = el instanceof HTMLInputElement && (el.type === 'checkbox' || el.type === 'radio')
      // ช่องที่ซ่อนแบบ sr-only (1×1px) ให้ <label for> ที่แต่งเป็นปุ่มรับการแตะแทน (เช่นปุ่มเลือกไฟล์)
      const own = el.getBoundingClientRect()
      const srOnlyLabel = el instanceof HTMLInputElement && own.width <= 1 && own.height <= 1 ? el.labels?.[0] : null
      const r = ((isToggle && el.closest('label')) || srOnlyLabel || el).getBoundingClientRect()
      // ยอมเศษพิกเซล: ปุ่ม h-11 ระหว่างแอนิเมชัน/การจัดวางทศนิยมวัดได้ 43.99px
      if (r.width < 43.5 || r.height < 43.5) out.push(`ปุ่มเล็ก ${Math.round(r.width)}×${Math.round(r.height)} "${name(el)}"`)
      // ปุ่มในกล่องที่ปัดแนวนอนได้จริงอยู่นอกจอได้โดยตั้งใจ ปัดไปก็เจอ
      // ต้องดู scrollWidth ด้วย: กล่อง overflow-y-auto ทำให้ overflowX คำนวณเป็น auto แม้ไม่มีอะไรให้ปัด
      const inScroller = (() => {
        for (let p = el.parentElement; p; p = p.parentElement) {
          if (/auto|scroll/.test(getComputedStyle(p).overflowX) && p.scrollWidth > p.clientWidth + 1) return true
        }
        return false
      })()
      if (!inScroller && (r.left < -1 || r.right > window.innerWidth + 1)) {
        out.push(`ปุ่มหลุดจอ x=${Math.round(r.left)}–${Math.round(r.right)} "${name(el)}"`)
      }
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
      // คำยาวไม่มีช่องว่าง (รหัสรุ่น, SKU) ดันข้อความออกนอกกรอบของตัวเองได้ ทั้งที่กรอบยังอยู่ในจอ
      const box = el as HTMLElement
      if (box.scrollWidth > box.clientWidth + 1 && getComputedStyle(el).overflowX === 'visible') {
        out.push(`ข้อความล้นกรอบ "${text.slice(0, 30)}"`)
      }
      // ตัวเลขที่ถูก truncate เหลือ "3..." อ่านค่าไม่ได้เลย (ชื่อสินค้ายาวถูกตัดได้ ตัวเลขไม่ได้)
      if (/^[\d.,%฿+\-\s]+$/.test(text) && box.scrollWidth > box.clientWidth + 1 && getComputedStyle(el).textOverflow === 'ellipsis') {
        out.push(`ตัวเลขถูกตัด "${text.slice(0, 30)}"`)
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
  }, root)
}
