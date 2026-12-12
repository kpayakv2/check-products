/**
 * กล่องยืนยันในแอป แทน window.confirm() ของเบราว์เซอร์ ซึ่งหน้าตาต่างกันทุกเครื่อง
 * ปุ่มเป็นภาษาอังกฤษตามเครื่อง และบนมือถือบางเครื่องแสดงชื่อโดเมนแทนหัวข้อ
 */
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { useConfirm } from '@/components/ui/ConfirmDialog'

function Harness() {
  const { ask, dialog } = useConfirm()
  const [result, setResult] = useState('ยังไม่ตอบ')
  return (
    <>
      <button
        onClick={async () => {
          const ok = await ask({
            title: 'ลบกฎนี้?',
            message: 'ตัวจัดหมวดจะไม่ใช้กฎนี้อีก',
            confirmLabel: 'ลบกฎ'
          })
          setResult(ok ? 'ตกลง' : 'ยกเลิก')
        }}
      >
        เปิด
      </button>
      <p data-testid="result">{result}</p>
      {dialog}
    </>
  )
}

const open = async () => {
  render(<Harness />)
  fireEvent.click(screen.getByRole('button', { name: 'เปิด' }))
  return screen.findByRole('dialog', { name: 'ลบกฎนี้?' })
}

it('แสดงหัวข้อ ข้อความ และปุ่มภาษาไทย', async () => {
  const dialog = await open()
  expect(dialog).toHaveTextContent('ตัวจัดหมวดจะไม่ใช้กฎนี้อีก')
  expect(screen.getByRole('button', { name: 'ลบกฎ' })).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'ยกเลิก' })).toBeInTheDocument()
})

it('กดปุ่มยืนยันแล้วได้ true และกล่องปิด', async () => {
  await open()
  fireEvent.click(screen.getByRole('button', { name: 'ลบกฎ' }))
  await waitFor(() => expect(screen.getByTestId('result')).toHaveTextContent('ตกลง'))
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
})

it('กดยกเลิกแล้วได้ false', async () => {
  await open()
  fireEvent.click(screen.getByRole('button', { name: 'ยกเลิก' }))
  await waitFor(() => expect(screen.getByTestId('result')).toHaveTextContent('ยกเลิก'))
})

it('กด Escape เท่ากับยกเลิก', async () => {
  await open()
  fireEvent.keyDown(document, { key: 'Escape' })
  await waitFor(() => expect(screen.getByTestId('result')).toHaveTextContent('ยกเลิก'))
})

it('โฟกัสเริ่มที่ปุ่มยกเลิก กด Enter พลาดจะไม่ลบ', async () => {
  await open()
  await waitFor(() => expect(screen.getByRole('button', { name: 'ยกเลิก' })).toHaveFocus())
})

describe('ไม่มีหน้าไหนเรียกกล่องของเบราว์เซอร์เอง', () => {
  // confirm()/alert() หยุดทั้งหน้า หน้าตาต่างกันทุกเครื่อง และ Playwright ต้องดัก 'dialog' แยกเอง
  const fs = jest.requireActual<typeof import('fs')>('fs')
  const path = jest.requireActual<typeof import('path')>('path')
  const APP_ROOT = path.resolve(__dirname, '..', '..', '..')
  const walk = (dir: string): string[] =>
    fs.readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
      const full = path.join(dir, entry.name)
      if (entry.isDirectory()) return walk(full)
      return /\.tsx?$/.test(entry.name) ? [full] : []
    })

  it('ใช้ useConfirm กับ toast แทน window.confirm / window.alert', () => {
    const offenders = ['app', 'components'].flatMap(dir => walk(path.join(APP_ROOT, dir))).flatMap(file =>
      fs
        .readFileSync(file, 'utf-8')
        .split('\n')
        .map((line, i) => ({ line: line.trim(), at: `${path.relative(APP_ROOT, file)}:${i + 1}` }))
        .filter(({ line }) => !line.startsWith('//') && !line.startsWith('*'))
        .filter(({ line }) => /(^|[^.\w])(window\.)?(confirm|alert|prompt)\(/.test(line))
        .map(({ at }) => at)
    )
    expect(offenders).toEqual([])
  })
})
