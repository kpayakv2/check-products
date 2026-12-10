import type { WizardItem } from '@/types/import'

/**
 * ชื่อสินค้าตามที่เขียนในไฟล์ — ใช้เป็น name_th ตอนบันทึก และส่งให้ตัวทายหมวด
 *
 * ชื่อที่ล้างแล้ว (_cleaned_name) ใช้หาของซ้ำ และเก็บไว้ที่ metadata.clean_name เท่านั้น
 * ตัวทายหมวดเทรนจากชื่อดิบ: ส่งชื่อดิบได้ 531/595 ส่งชื่อที่ล้างแล้วได้ 527/595
 * ขั้นบันทึก (commitDedup) กับขั้นจับคู่ชื่อ → id (commitCategories) ต้องใช้ฟังก์ชันนี้ตัวเดียวกัน
 */
export const wizardItemOriginalName = (item: WizardItem): string => {
  for (const value of [item._original_name, item.name_th, item.name, item._cleaned_name]) {
    if (typeof value === 'string' && value.trim()) return value.trim()
  }
  return ''
}
