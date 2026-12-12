/**
 * สีหลักของแอปคือ indigo (ปุ่ม ไฮไลต์ วงโฟกัส ~330 จุด) แต่ `primary` ใน tailwind.config
 * เคยตั้งเป็นฟ้า sky และหน้าที่ตกแต่งใช้ blue/purple/violet/sky ปนกัน
 * สีที่สื่อความหมาย (emerald สำเร็จ, rose ผิด/ลบ, amber เตือน, blue "กำลังทำ"/"ของใหม่") ไม่นับเป็นสีแบรนด์
 *
 * @jest-environment node
 */
import fs from 'fs'
import path from 'path'
import colors from 'tailwindcss/colors'

const APP_ROOT = path.resolve(__dirname, '..', '..')
// eslint-disable-next-line @typescript-eslint/no-var-requires
const config = require(path.join(APP_ROOT, 'tailwind.config.js'))

it('primary ใน tailwind.config คือ indigo', () => {
  const primary = config.theme.extend.colors.primary
  for (const shade of ['50', '100', '500', '600', '700', '900'] as const) {
    expect(primary[shade].toLowerCase()).toBe(colors.indigo[shade])
  }
})

it('theme-color ของเบราว์เซอร์มือถือเป็น indigo-600', () => {
  const layout = fs.readFileSync(path.join(APP_ROOT, 'app', 'layout.tsx'), 'utf-8')
  expect(layout).toContain(`<meta name="theme-color" content="${colors.indigo[600]}" />`)
})

it('ไม่มีไล่สีแบรนด์ม่วง/ฟ้า (from-/via-/to- purple, blue, pink, sky)', () => {
  const walk = (dir: string): string[] =>
    fs.readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
      const full = path.join(dir, entry.name)
      if (entry.isDirectory()) return walk(full)
      return entry.name.endsWith('.tsx') ? [full] : []
    })
  const offenders = ['app', 'components']
    .flatMap(dir => walk(path.join(APP_ROOT, dir)))
    .filter(file => /\b(from|via|to)-(purple|blue|pink|sky|violet)-\d/.test(fs.readFileSync(file, 'utf-8')))
    .map(file => path.relative(APP_ROOT, file))
  expect(offenders).toEqual([])
})
