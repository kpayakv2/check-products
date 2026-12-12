'use client'

import { useCallback, useRef, useState } from 'react'
import Modal, { FOCUS_RING } from '@/components/ui/Modal'

export interface ConfirmOptions {
  title: string
  message?: string
  confirmLabel?: string
  cancelLabel?: string
  /** danger = ปุ่มยืนยันสีแดง ใช้กับการลบหรืออะไรที่ย้อนกลับไม่ได้ */
  tone?: 'danger' | 'default'
}

type PendingConfirm = ConfirmOptions & { resolve: (ok: boolean) => void }

/**
 * กล่องยืนยันในแอป แทน window.confirm() — `await ask({...})` ได้ true เมื่อกดยืนยัน
 * ปิดด้วยยกเลิก, Escape หรือคลิกพื้นหลัง = false · โฟกัสเริ่มที่ปุ่มยกเลิก กด Enter พลาดจะไม่ลบ
 * ต้องวาง `{dialog}` ไว้ใน JSX ของคอมโพเนนต์ที่เรียกด้วย
 */
export function useConfirm() {
  const [pending, setPending] = useState<PendingConfirm | null>(null)
  const cancelRef = useRef<HTMLButtonElement | null>(null)

  const ask = useCallback(
    (options: ConfirmOptions) => new Promise<boolean>(resolve => setPending({ ...options, resolve })),
    []
  )

  const settle = (ok: boolean) => {
    pending?.resolve(ok)
    setPending(null)
  }

  const danger = (pending?.tone ?? 'danger') === 'danger'

  const dialog = (
    <Modal
      isOpen={pending !== null}
      onClose={() => settle(false)}
      title={pending?.title}
      titleId="confirm-dialog-title"
      maxWidth="max-w-md"
      initialFocusRef={cancelRef}
      showCloseButton={false}
      dataTestId="confirm-dialog"
    >
      {pending?.message && (
        <p className="text-base text-slate-700 thai-text leading-relaxed mb-6 break-words">{pending.message}</p>
      )}
      <div className="flex flex-col-reverse sm:flex-row sm:justify-end gap-3">
        <button
          ref={cancelRef}
          type="button"
          onClick={() => settle(false)}
          className={`min-h-[44px] px-5 rounded-xl border border-slate-300 bg-white text-slate-700 font-bold hover:bg-slate-50 transition-colors ${FOCUS_RING}`}
        >
          {pending?.cancelLabel ?? 'ยกเลิก'}
        </button>
        <button
          type="button"
          data-testid="confirm-dialog-accept"
          onClick={() => settle(true)}
          className={`min-h-[44px] px-5 rounded-xl font-bold text-white transition-colors ${
            danger ? 'bg-rose-600 hover:bg-rose-700' : 'bg-indigo-600 hover:bg-indigo-700'
          } ${FOCUS_RING}`}
        >
          {pending?.confirmLabel ?? 'ยืนยัน'}
        </button>
      </div>
    </Modal>
  )

  return { ask, dialog }
}
