/**
 * ข้อความบนจอเป็นภาษาไทย — คนในออฟฟิศเป็นคนใช้ ไม่ใช่นักพัฒนา
 * เดิมมีหัวข้อ/ปุ่ม/ป้ายภาษาอังกฤษ ~370 จุด (Workspace Portability, Commit Infrastructure, Neural Optimized …)
 * และวงเล็บอังกฤษซ้ำความไทย ("ตรวจสอบแล้ว (Verified)")
 *
 * เก็บได้เฉพาะคำที่คนออฟฟิศใช้จริง (SKU, POS, AI, CSV …) ชื่อเฉพาะ และปุ่มคีย์บอร์ด — เพิ่มใน ALLOWED เมื่อจำเป็นจริง
 *
 * @jest-environment node
 */
import fs from 'fs'
import path from 'path'
import ts from 'typescript'

const APP_ROOT = path.resolve(__dirname, '..', '..')

const ALLOWED_WORDS = new Set([
  // ตัวอย่างในช่องชื่อภาษาอังกฤษของหมวด / รหัสชุดคำพ้องที่เป็นตัวพิมพ์ใหญ่
  'Stationery', 'SMARTPHONE',
  'SKU', 'POS', 'AI', 'ML', 'CSV', 'TXT', 'TSV', 'XLSX', 'JSON', 'Excel', 'Regex', 'VAT', 'THB', 'MB', 'KB', 'ms',
  'EAN', 'ID', 'URL', 'Enter', 'Esc', 'Tab', 'Shift', 'Space',
  'OpenAI', 'Hugging', 'Face', 'Multilingual', 'Large', 'Ada', 'V2', 'E5', 'MiniLM', 'Gemini', 'Supabase', 'FastAPI'
].map(w => w.toLowerCase()))

// ไฟล์ที่ไม่มีหน้าไหนเรียกใช้ — ไม่โชว์บนจอ
const SKIP_FILES = new Set([path.join('components', 'Search', 'HybridSearch.tsx')])

const VISIBLE_PROPS = new Set(['title', 'placeholder', 'aria-label', 'label', 'alt', 'subtitle', 'description', 'thaiTitle', 'hint', 'message', 'confirmLabel', 'cancelLabel'])

const englishWords = (text: string) =>
  (text.replace(/\$\{[^}]*\}/g, ' ').replace(/&[a-z]+;/g, ' ').match(/[A-Za-z][A-Za-z0-9]*/g) ?? []).filter(w => !ALLOWED_WORDS.has(w.toLowerCase()) && !/^[A-Z]$/.test(w))

const walk = (dir: string): string[] =>
  fs.readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) return walk(full)
    return entry.name.endsWith('.tsx') ? [full] : []
  })

function visibleStrings(file: string): { line: number; text: string }[] {
  const src = ts.createSourceFile(file, fs.readFileSync(file, 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX)
  const found: { line: number; text: string }[] = []
  const add = (node: ts.Node, text: string) => {
    const t = text.replace(/\s+/g, ' ').trim()
    if (t) found.push({ line: src.getLineAndCharacterOfPosition(node.getStart()).line + 1, text: t })
  }
  const literal = (e: ts.Expression | undefined) =>
    e && (ts.isStringLiteral(e) || ts.isNoSubstitutionTemplateLiteral(e) || ts.isTemplateExpression(e)) ? e.getText().slice(1, -1) : null
  const visit = (n: ts.Node) => {
    if (ts.isJsxText(n)) add(n, n.text)
    else if (ts.isJsxAttribute(n) && VISIBLE_PROPS.has(n.name.getText()) && n.initializer) {
      const i = n.initializer
      const text = ts.isStringLiteral(i) ? i.text : ts.isJsxExpression(i) ? literal(i.expression) : null
      if (text) add(i, text)
    } else if (ts.isPropertyAssignment(n) && VISIBLE_PROPS.has(n.name.getText())) {
      const text = literal(n.initializer)
      if (text) add(n, text)
    } else if (ts.isCallExpression(n) && /^toast(\.\w+)?$/.test(n.expression.getText())) {
      const text = literal(n.arguments[0])
      if (text) add(n, text)
    } else if (ts.isJsxExpression(n) && n.expression && ts.isStringLiteral(n.expression) && ts.isJsxElement(n.parent)) {
      add(n, n.expression.text)
    } else if (ts.isConditionalExpression(n) && ts.isJsxExpression(n.parent) && (ts.isJsxElement(n.parent.parent) || ts.isJsxFragment(n.parent.parent))) {
      for (const branch of [n.whenTrue, n.whenFalse]) if (ts.isStringLiteral(branch)) add(branch, branch.text)
    }
    ts.forEachChild(n, visit)
  }
  visit(src)
  return found
}

it('ข้อความที่โชว์บนจอไม่มีภาษาอังกฤษนอกคำที่อนุญาต', () => {
  const offenders = ['app', 'components']
    .flatMap(dir => walk(path.join(APP_ROOT, dir)))
    .filter(file => !SKIP_FILES.has(path.relative(APP_ROOT, file)))
    .flatMap(file =>
      visibleStrings(file)
        .filter(({ text }) => englishWords(text).length > 0)
        .map(({ line, text }) => `${path.relative(APP_ROOT, file)}:${line} ${text.slice(0, 70)}`)
    )
  expect(offenders).toEqual([])
})

it('ข้อความบนจอไม่เรียกชื่อใครเป็นการส่วนตัว และไม่ลงท้ายครับ/ค่ะ — หลายคนในออฟฟิศใช้ร่วมกัน', () => {
  const offenders = ['app', 'components']
    .flatMap(dir => walk(path.join(APP_ROOT, dir)))
    .filter(file => !SKIP_FILES.has(path.relative(APP_ROOT, file)))
    .flatMap(file =>
      visibleStrings(file)
        .filter(({ text }) => /พี่|ครับ|ค่ะ|คะ(?![\u0E00-\u0E7F])/.test(text))
        .map(({ line, text }) => `${path.relative(APP_ROOT, file)}:${line} ${text.slice(0, 70)}`)
    )
  expect(offenders).toEqual([])
})
