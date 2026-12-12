/**
 * อีโมจิหน้าตาต่างกันทุกเครื่อง (Windows/Android/iOS) อ่านกับโปรแกรมอ่านหน้าจอเป็นชื่อยาว ๆ
 * ("ใบหน้าหุ่นยนต์") และสีไม่เข้ากับป้าย — ใช้ไอคอน lucide ที่ซ่อนจากโปรแกรมอ่านหน้าจอแทน
 *
 * @jest-environment node
 */
import fs from 'fs'
import path from 'path'

const APP_ROOT = path.resolve(__dirname, '..', '..')
const EMOJI = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B50}]/u

const walk = (dir: string): string[] =>
  fs.readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) return walk(full)
    return entry.name.endsWith('.tsx') ? [full] : []
  })

it('ไม่มีอีโมจิในข้อความที่แสดงบนจอ', () => {
  const offenders = ['app', 'components'].flatMap(dir => walk(path.join(APP_ROOT, dir))).flatMap(file =>
    fs
      .readFileSync(file, 'utf-8')
      .split('\n')
      .map((line, i) => ({ line: line.trim(), at: `${path.relative(APP_ROOT, file)}:${i + 1}` }))
      .filter(({ line }) => !/^(\/\/|\*|\/\*|\{\/\*)/.test(line) && !line.includes('console.'))
      .filter(({ line }) => EMOJI.test(line))
      .map(({ at, line }) => `${at} ${line.slice(0, 60)}`)
  )
  expect(offenders).toEqual([])
})
