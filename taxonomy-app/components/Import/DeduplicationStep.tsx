'use client'

import { useState, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  CopyIcon, CheckCircleIcon, ArrowRightIcon, AlertTriangleIcon,
  ScaleIcon, WifiOffIcon, RefreshCwIcon
} from 'lucide-react'
import { isPriceMismatch, classifyDedupBucket, isMlAutoNew, type IdentityVerdict } from '@/utils/price'
import type { DedupBucket, DedupResults, WizardItem } from '@/types/import'
import type { ImportDeduplicationResponse, ProductMatchResult } from '@/types'
import { FOCUS_RING } from '@/components/ui/Modal'
import { wizardItemOriginalName } from '@/utils/wizard-item-name'

type DedupItem = WizardItem

/** รับเฉพาะรูปแบบที่ตกลงไว้ — ผลที่ไม่มี results เป็น list (เช่น backend รุ่นเก่าที่คืน list เปล่า) ถือว่าพัง ไม่เดาเอง */
function parseDedupResponse(body: unknown): ImportDeduplicationResponse {
  const candidate = body as Partial<ImportDeduplicationResponse> | null
  if (!candidate || typeof candidate !== 'object' || !Array.isArray(candidate.results)) {
    throw new Error('ผลตรวจซ้ำจากระบบไม่อยู่ในรูปแบบที่ตกลงไว้')
  }
  return {
    results: candidate.results,
    fallback_active: candidate.fallback_active === true,
    system_warnings: Array.isArray(candidate.system_warnings) ? candidate.system_warnings : [],
  }
}

interface DeduplicationStepProps {
  cleanedData: WizardItem[]
  onComplete: (deduped: WizardItem[]) => void
  onBack?: () => void
}

export default function DeduplicationStep({
  cleanedData,
  onComplete,
  onBack
}: DeduplicationStepProps) {
  const [isProcessing, setIsProcessing] = useState(true)
  const [progress, setProgress] = useState(0)
  const [statusMsg, setStatusMsg] = useState('กำลังเชื่อมต่อระบบแนะนำอัจฉริยะ...')
  const [isMock, setIsMock] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // backend ใช้ระบบสำรองแทนโมเดล ML ตรวจซ้ำ — null คือโมเดลทำงานปกติ
  const [mlFallbackWarnings, setMlFallbackWarnings] = useState<string[] | null>(null)
  const [dedupResults, setDedupResults] = useState<DedupResults>({ 
    autoMerged: [], autoCreated: [], reviewZone: [] 
  })
  // ตรวจทีละรายการเหมือนหน้า Data Quality → ตรวจของซ้ำในคลัง
  // เก็บผลไว้ในเครื่องก่อน ยิงขึ้นฐานข้อมูลทีเดียวตอนจบขั้นตอน — ต่างจากหน้านั้นตรงที่
  // สินค้ายังไม่มีอยู่จริงในฐานข้อมูล เพิ่งจะถูกสร้างตอน commit จึงยิง API รายตัวไม่ได้
  const [reviewIndex, setReviewIndex] = useState(0)

  useEffect(() => {
    runDeduplication()
  }, [cleanedData])

  const runDeduplication = async () => {
    setIsProcessing(true)
    setProgress(10)
    setStatusMsg('กำลังส่งข้อมูลไปยังระบบประมวลผลอัจฉริยะ...')
    setError(null)
    setMlFallbackWarnings(null)

    try {
      const apiBase = process.env.NEXT_PUBLIC_API_URL || '/api/fastapi'

      setProgress(30)
      setStatusMsg(`กำลังส่งสินค้าใหม่ให้ AI ทำการเปรียบเทียบเชิงลึก...`)

      // ส่งชื่อตามไฟล์ ไม่ใช่ชื่อที่ล้างแล้ว: endpoint ล้างด้วยตัวเดียวกับ /clean เองอยู่แล้ว
      // และ ML ตรวจซ้ำเทรนจากชื่อดิบ — ส่งชื่อที่ล้างแล้วคือป้อนข้อมูลคนละแบบกับที่วัดผลไว้
      const validItems = cleanedData.filter((item) => wizardItemOriginalName(item))
      const productNames = validItems.map(wizardItemOriginalName)
      const barcodes = validItems.map((item) => (typeof item.barcode === 'string' && item.barcode.trim() ? item.barcode.trim() : null))

      const res = await fetch(`${apiBase}/api/v1/match/import-dedup`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ products: productNames, barcodes, threshold: 0.75 }),
        signal: AbortSignal.timeout(120000)
      })

      setProgress(70)
      setStatusMsg('กำลังวิเคราะห์และจัดหมวดหมู่ความซ้ำซ้อนด้วย Machine Learning...')

      if (!res.ok) {
        throw new Error(`Backend ตอบกลับ ${res.status}: ${await res.text()}`)
      }

      const dedup = parseDedupResponse(await res.json())
      setProgress(85)

      // Create lookup map from query name to matched result
      const matchMap = new Map<string, ProductMatchResult>()
      dedup.results.forEach((match) => {
        matchMap.set(match.newProduct.toLowerCase(), match)
      })

      const autoMerged: DedupItem[] = []
      const autoCreated: DedupItem[] = []
      const reviewZone: DedupItem[] = []

      cleanedData.forEach((item: any) => {
        const itemName = wizardItemOriginalName(item).toLowerCase()
        const match = matchMap.get(itemName)

        if (match) {
          const identity = (match.identityVerdict ?? undefined) as IdentityVerdict | undefined
          const score = match.similarity || 0
          const priceMismatch = isPriceMismatch(item.price, match.oldPrice)
          const enriched: DedupItem = {
            ...item,
            _similarity_score: score,
            _matched_with: match.oldProduct || 'สินค้าในระบบ',
            // ต้องใช้ oldProductId (id จริงของสินค้าในคลัง) — `match.id` เป็นเลขลำดับรีวิว
            // เช่น "review_1" ใช้เป็น FK ไม่ได้
            _matched_id: match.oldProductId,
            _source: 'backend',
            // ราคาแนบไว้เสมอเมื่อมี match — ใช้โชว์เป็นข้อมูลช่วยตรวจใน review zone
            // ไม่ว่าจะ mismatch หรือไม่ (ราคาตรงกันก็ช่วยยืนยันว่าน่าจะเป็นของซ้ำจริง)
            _new_price: item.price,
            _old_price: match.oldPrice,
            _old_barcode: match.oldBarcode ?? null,
            _old_cost: match.oldCost ?? null,
            _matched_by: match.matchedBy ?? 'embedding',
            _price_mismatch: priceMismatch
          }

          // _bucket ต้องติดไปกับข้อมูลด้วย ขั้นถัดไปใช้ตัดสินว่าจะบันทึกด้วยสถานะอะไร
          const bucket = classifyDedupBucket(
            score,
            match.mlPrediction,
            item.price,
            match.oldPrice,
            identity,
            match.mlAutoNew
          )
          if (bucket === 'duplicate') {
            autoMerged.push({ ...enriched, _bucket: 'duplicate' })
          } else if (bucket === 'review') {
            reviewZone.push({ ...enriched, _bucket: 'review' })
          } else {
            autoCreated.push({
              ...enriched,
              _bucket: 'new',
              _ml_auto_new: isMlAutoNew(score, identity, match.mlAutoNew),
            })
          }
        } else {
          autoCreated.push({
            ...item,
            _similarity_score: 0,
            _matched_with: '',
            _bucket: 'new',
            _source: 'backend'
          })
        }
      })

      setDedupResults({ autoMerged, autoCreated, reviewZone })
      setMlFallbackWarnings(dedup.fallback_active ? dedup.system_warnings ?? [] : null)
      // ตรวจใหม่ทั้งชุด ต้องกลับไปเริ่มที่รายการแรกเสมอ
      setReviewIndex(0)
      setIsMock(false)
      setProgress(100)
    } catch (err: any) {
      console.warn('Backend dedup failed, using mock:', err.message)
      setError(err.message)
      setStatusMsg('Backend ไม่ตอบสนอง — ใช้ข้อมูลจำลองแทน')
      setIsMock(true)
      // Fallback mock
      fallbackMock()
    } finally {
      setTimeout(() => setIsProcessing(false), 300)
    }
  }

  const fallbackMock = () => {
    const autoMerged: DedupItem[] = []
    const autoCreated: DedupItem[] = []
    const reviewZone: DedupItem[] = []

    cleanedData.forEach((item: any, index: number) => {
      const mockScore = 0.6 + (Math.random() * 0.4)
      const enriched: DedupItem = {
        ...item,
        _similarity_score: mockScore,
        _matched_with: `สินค้าอ้างอิง_${Math.floor(Math.random() * 100)}`,
        _source: 'mock'
      }
      if (mockScore >= 0.95) autoMerged.push({ ...enriched, _bucket: 'duplicate' })
      else if (mockScore <= 0.79) autoCreated.push({ ...enriched, _bucket: 'new' })
      else reviewZone.push({ ...enriched, _bucket: 'review' })
    })
    setDedupResults({ autoMerged, autoCreated, reviewZone })
    setReviewIndex(0)
    setProgress(100)
  }

  /**
   * บันทึกผลตัดสินของรายการปัจจุบันแล้วเลื่อนไปรายการถัดไป
   *
   * 'review' = ยังไม่ตัดสิน ปล่อยให้ไปตัดสินต่อที่หน้า Data Quality → Verify
   * ซึ่งเป็นพฤติกรรมเดิมของทุกรายการในโซนนี้ การกดข้ามจึงไม่ทำให้เสียข้อมูล
   */
  const decideCurrent = useCallback((bucket: DedupBucket) => {
    setDedupResults((prev) => {
      if (!prev.reviewZone[reviewIndex]) return prev
      const reviewZone = prev.reviewZone.map((item, i) =>
        i === reviewIndex ? { ...item, _bucket: bucket, _reviewed_by_user: true } : item
      )
      return { ...prev, reviewZone }
    })
    setReviewIndex((i) => Math.min(i + 1, dedupResults.reviewZone.length))
  }, [reviewIndex, dedupResults.reviewZone.length])

  const currentReviewItem = dedupResults.reviewZone[reviewIndex]
  const mlAutoNewCount = dedupResults.autoCreated.filter((item) => item._ml_auto_new).length
  // ต้องระบุชนิดของตัวสะสมเอง — WizardItem มี index signature จึงรับ object literal นี้ได้ด้วย
  // TypeScript เลยเลือก overload ที่ตัวสะสมเป็น WizardItem แล้วค่าที่นับออกมากลายเป็น unknown
  const reviewDecidedCounts = dedupResults.reviewZone.reduce<{
    duplicate: number
    new: number
    skipped: number
  }>(
    (acc, item) => {
      if (!item._reviewed_by_user) return acc
      if (item._bucket === 'duplicate') acc.duplicate += 1
      else if (item._bucket === 'new') acc.new += 1
      else acc.skipped += 1
      return acc
    },
    { duplicate: 0, new: 0, skipped: 0 }
  )
  const reviewDecidedCount =
    reviewDecidedCounts.duplicate + reviewDecidedCounts.new + reviewDecidedCounts.skipped

  // ปุ่มลัดชุดเดียวกับหน้าตรวจของซ้ำในคลัง รวมทั้งผังแป้นไทย
  // ผู้ใช้ที่ชินกับหน้านั้นแล้วจะใช้ที่นี่ได้ทันทีโดยไม่ต้องจำใหม่
  useEffect(() => {
    if (isProcessing || !dedupResults.reviewZone[reviewIndex]) return

    const handleKeyDown = (e: KeyboardEvent) => {
      const tag = document.activeElement?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA') return

      const key = e.key.toLowerCase()
      const code = e.code

      if (code === 'KeyA' || code === 'ArrowLeft' || key === 'a' || key === 'ฟ' || key === 'ฤ') {
        e.preventDefault()
        decideCurrent('duplicate')
      } else if (code === 'KeyD' || code === 'ArrowRight' || key === 'd' || key === 'ก' || key === 'ฏ') {
        e.preventDefault()
        decideCurrent('new')
      } else if (code === 'KeyS' || code === 'ArrowDown' || key === 's' || key === 'ห' || key === 'ฆ') {
        e.preventDefault()
        decideCurrent('review')
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [isProcessing, dedupResults.reviewZone, reviewIndex, decideCurrent])

  if (isProcessing) {
    return (
      <div className="flex flex-col items-center justify-center py-32 space-y-6" role="status" aria-live="polite">
        <div className="relative">
          <div className="w-24 h-24 border-4 border-indigo-100 border-t-indigo-600 rounded-full motion-safe:animate-spin"></div>
          <CopyIcon className="w-8 h-8 text-indigo-600 absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 motion-safe:animate-pulse" aria-hidden="true" />
        </div>
        <div className="text-center space-y-3 w-80">
          <h3 className="text-xl font-bold text-slate-800 thai-text">กำลังค้นหาสินค้าซ้ำด้วยระบบประมวลผลอัจฉริยะ...</h3>
          <p className="text-slate-600 thai-text text-sm">{statusMsg}</p>
          <div 
            className="w-full bg-slate-100 rounded-full h-2"
            role="progressbar"
            aria-valuenow={progress}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="ความคืบหน้าการค้นหาสินค้าซ้ำ"
          >
            <motion.div 
              className="h-2 bg-indigo-600 rounded-full"
              initial={{ width: 0 }}
              animate={{ width: `${progress}%` }}
              transition={{ duration: 0.5 }}
            />
          </div>
          <p className="text-xs font-bold text-slate-600">{progress}%</p>
        </div>
      </div>
    )
  }

  return (
    <div className="max-w-6xl mx-auto space-y-8 pb-20">
      {/* Source Badge */}
      {isMock && (
        <div className="bg-amber-50 border border-amber-200 rounded-2xl p-4 flex items-center gap-3">
          <WifiOffIcon className="w-5 h-5 text-amber-700 shrink-0" aria-hidden="true" />
          <div className="flex-1">
            <p className="font-bold text-amber-900 thai-text text-sm">ระบบประมวลผลอัจฉริยะไม่พร้อมใช้งาน</p>
            <p className="text-amber-800 text-sm thai-text">{error} — แสดงผลจำลองเท่านั้น</p>
          </div>
          <button 
            onClick={runDeduplication}
            className={`flex items-center gap-1 text-amber-900 text-sm font-bold hover:text-amber-950 transition-colors px-2 py-1 rounded-lg ${FOCUS_RING}`}
          >
            <RefreshCwIcon className="w-4 h-4" aria-hidden="true" /> ลองใหม่
          </button>
        </div>
      )}

      {/* โมเดล ML ตรวจซ้ำไม่ได้ทำงาน — ผลยังมาจากระบบจริง แต่คะแนนมาจากความคล้ายของชื่ออย่างเดียว */}
      {mlFallbackWarnings && (
        <div
          role="alert"
          aria-labelledby="dedup-ml-fallback-title"
          className="bg-amber-50 border border-amber-300 rounded-2xl p-4 flex items-start gap-3"
        >
          <AlertTriangleIcon className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" aria-hidden="true" />
          <div className="flex-1 min-w-0 space-y-1">
            <p id="dedup-ml-fallback-title" className="font-bold text-amber-900 thai-text text-sm">
              ตรวจซ้ำรอบนี้ไม่ได้ใช้โมเดล ML
            </p>
            <p className="text-amber-800 text-sm thai-text">
              คะแนนทุกคู่มาจากความคล้ายของชื่ออย่างเดียว ไม่มี ML ช่วยคัด — ตรวจรายการที่ก้ำกึ่งให้ละเอียดกว่าปกติ
            </p>
            {mlFallbackWarnings.length > 0 && (
              <ul className="list-disc list-inside text-amber-800 text-sm thai-text break-words">
                {mlFallbackWarnings.map((message) => (
                  <li key={message}>{message}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* Header Info */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-3xl font-black text-slate-900 tracking-tight mb-2 flex items-center gap-3">
            <CopyIcon className="w-8 h-8 text-indigo-600" aria-hidden="true" />
            ตรวจสินค้าชื่อคล้าย
          </h2>
          <p className="text-slate-600 font-medium thai-text">
            ระบบได้จัดกลุ่มสินค้าตามความคล้ายคลึงเชิงความหมาย{!isMock && ' — ข้อมูลจากระบบวิเคราะห์จริง'} เพื่อลดภาระการตรวจสอบของคุณ
          </p>
        </div>
      </div>

      {/* Triage Dashboard */}
      <div className="grid grid-cols-3 gap-6">
        <div className="bg-emerald-50 border border-emerald-100 rounded-3xl p-6 relative overflow-hidden">
          <h4 className="text-emerald-900 font-bold thai-text mb-1">รวมเป็นของชิ้นเดียวกันอัตโนมัติ</h4>
          <p className="text-emerald-800 text-sm font-bold mb-4 thai-text">มั่นใจเกิน 95%</p>
          <div className="text-4xl font-black text-emerald-800">{dedupResults.autoMerged.length}</div>
        </div>
        <div className="bg-amber-50 border border-amber-200 rounded-3xl p-6 relative overflow-hidden ring-4 ring-amber-500/20">
          <h4 className="text-amber-900 font-bold thai-text mb-1 flex items-center gap-2">
            รอการตรวจสอบ <AlertTriangleIcon className="w-4 h-4 text-amber-700" aria-hidden="true" />
          </h4>
          <p className="text-amber-800 text-sm font-bold mb-4">ก้ำกึ่ง 80-94%</p>
          <div className="text-4xl font-black text-amber-800">{dedupResults.reviewZone.length}</div>
        </div>
        <div className="bg-blue-50 border border-blue-100 rounded-3xl p-6 relative overflow-hidden">
          <h4 className="text-blue-900 font-bold thai-text mb-1">สร้างเป็นของใหม่</h4>
          <p className="text-blue-800 text-sm font-bold mb-4 thai-text">เหมือนกันไม่ถึง 80%</p>
          <div className="text-4xl font-black text-blue-800">{dedupResults.autoCreated.length}</div>
          {mlAutoNewCount > 0 && (
            <p className="text-xs font-bold text-blue-900 mt-2 thai-text">
              ML ตัดสินว่าเป็นของใหม่ {mlAutoNewCount} รายการ (ก้ำกึ่ง 80-94%)
            </p>
          )}
        </div>
      </div>

      {/* Review Zone — ตรวจทีละรายการ */}
      <div className="premium-card bg-white border border-slate-200 shadow-xl rounded-3xl overflow-hidden">
        <div className="p-6 border-b border-slate-100 bg-slate-50/50 flex items-center justify-between">
          <h3 className="font-bold text-slate-800 thai-text">
            รายการที่ต้องตรวจสอบ ({dedupResults.reviewZone.length})
          </h3>
          {dedupResults.reviewZone.length > 0 && (
            <span className="px-5 py-2 bg-indigo-600 rounded-2xl text-white font-black text-sm shadow-lg shadow-indigo-100">
              {Math.min(reviewIndex + 1, dedupResults.reviewZone.length)} / {dedupResults.reviewZone.length}
            </span>
          )}
        </div>

        {currentReviewItem ? (
          <div className="p-8 space-y-8">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 relative">
              <div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 z-20 hidden lg:flex w-16 h-16 rounded-full bg-white shadow-2xl border border-slate-100 items-center justify-center">
                <div className="text-xs font-black text-amber-800">
                  {((currentReviewItem._similarity_score ?? 0) * 100).toFixed(0)}%
                </div>
              </div>

              <div className="border border-slate-100 rounded-3xl overflow-hidden">
                <div className="px-6 py-3 bg-indigo-700 text-white flex items-center justify-between gap-2">
                  <span className="text-sm font-bold thai-text">สินค้าที่อัปโหลด</span>
                  {currentReviewItem._matched_by === 'barcode_exact' && (
                    <span className="px-2.5 py-0.5 rounded-full text-xs font-black bg-emerald-500 text-white thai-text">
                      ตรงบาร์โค้ด
                    </span>
                  )}
                </div>
                <div className="p-8 min-h-[140px] flex flex-col justify-between gap-4">
                  <p className="text-lg font-black text-slate-800 thai-text leading-relaxed">
                    {currentReviewItem._cleaned_name}
                  </p>
                  <div className="flex flex-wrap gap-3 text-xs font-bold text-slate-700">
                    {currentReviewItem._new_price != null && (
                      <span className="px-2.5 py-1 rounded-lg bg-slate-100">ขาย ฿{currentReviewItem._new_price}</span>
                    )}
                    {currentReviewItem.cost != null && (
                      <span className="px-2.5 py-1 rounded-lg bg-slate-100">ทุน ฿{currentReviewItem.cost}</span>
                    )}
                    {currentReviewItem.barcode && (
                      <span className="px-2.5 py-1 rounded-lg bg-slate-100 font-mono">บาร์โค้ด: {currentReviewItem.barcode}</span>
                    )}
                  </div>
                </div>
              </div>

              <div className="border border-slate-100 rounded-3xl overflow-hidden">
                <div className="px-6 py-3 bg-emerald-700 text-white">
                  <span className="text-sm font-bold thai-text">สินค้าในระบบ (อาจจะซ้ำ)</span>
                </div>
                <div className="p-8 min-h-[140px] flex flex-col justify-between gap-4">
                  <p className="text-lg font-black text-slate-800 thai-text leading-relaxed">
                    {currentReviewItem._matched_with}
                  </p>
                  <div className="flex flex-wrap gap-3 text-xs font-bold text-slate-700">
                    {currentReviewItem._old_price != null && (
                      <span className="px-2.5 py-1 rounded-lg bg-slate-100">ขาย ฿{currentReviewItem._old_price}</span>
                    )}
                    {currentReviewItem._old_cost != null && (
                      <span className="px-2.5 py-1 rounded-lg bg-slate-100">ทุน ฿{currentReviewItem._old_cost}</span>
                    )}
                    {currentReviewItem._old_barcode && (
                      <span className="px-2.5 py-1 rounded-lg bg-slate-100 font-mono">บาร์โค้ด: {currentReviewItem._old_barcode}</span>
                    )}
                  </div>
                </div>
              </div>
            </div>

            {currentReviewItem.barcode && currentReviewItem._old_barcode && currentReviewItem.barcode.trim() !== currentReviewItem._old_barcode.trim() && (
              <div className="flex items-center gap-2 text-xs font-bold text-amber-900 bg-amber-50 border border-amber-200 px-4 py-2.5 rounded-xl w-fit mx-auto thai-text" role="alert">
                <AlertTriangleIcon className="w-4 h-4 text-amber-700" aria-hidden="true" />
                บาร์โค้ดต่างกัน ({currentReviewItem._old_barcode} → {currentReviewItem.barcode})
              </div>
            )}

            {currentReviewItem._price_mismatch && (
              <div className="flex items-center gap-2 text-xs font-bold text-rose-800 bg-rose-50 border border-rose-200 px-4 py-2.5 rounded-xl w-fit mx-auto thai-text" role="alert">
                <AlertTriangleIcon className="w-4 h-4 text-rose-700" aria-hidden="true" />
                ราคาต่างกันมาก (฿{currentReviewItem._old_price} → ฿{currentReviewItem._new_price}) อาจเป็นคนละสินค้า
              </div>
            )}

            <div className="bg-slate-950 p-8 rounded-[2.5rem] text-center relative overflow-hidden">
              <div className="relative z-10">
                <h4 className="text-base font-black text-white thai-text mb-2">สินค้าชิ้นนี้ซ้ำกับของในสตอกหรือไม่</h4>
                <p className="text-xs text-slate-300 font-bold uppercase tracking-widest mb-8 thai-text">
                  ใช้ปุ่มลัด [A] [S] [D] หรือปุ่มลูกศร [←] [↓] [→] เพื่อทำงานได้เร็วขึ้น
                </p>

                <div className="flex flex-col md:flex-row justify-center items-stretch gap-4">
                  <button
                    onClick={() => decideCurrent('duplicate')}
                    className={`flex-1 px-6 py-4 bg-emerald-700 hover:bg-emerald-800 text-white rounded-2xl font-black text-sm transition-all active:scale-95 thai-text ${FOCUS_RING}`}
                  >
                    ซ้ำ — มีอยู่แล้วในสตอก
                    <span className="block text-xs font-bold text-emerald-100 mt-1 tracking-widest">[A] / [←]</span>
                  </button>
                  <button
                    onClick={() => decideCurrent('review')}
                    className={`flex-1 px-6 py-4 bg-white/10 hover:bg-white/20 text-white rounded-2xl font-black text-sm transition-all active:scale-95 thai-text ${FOCUS_RING}`}
                  >
                    ยังไม่ตัดสิน — ไว้ดูที่แท็บตรวจหมวดหมู่ ในศูนย์ตรวจสอบข้อมูล
                    <span className="block text-xs font-bold text-slate-300 mt-1 tracking-widest">[S] / [↓]</span>
                  </button>
                  <button
                    onClick={() => decideCurrent('new')}
                    className={`flex-1 px-6 py-4 bg-blue-700 hover:bg-blue-800 text-white rounded-2xl font-black text-sm transition-all active:scale-95 thai-text ${FOCUS_RING}`}
                  >
                    คนละตัว — เป็นของใหม่
                    <span className="block text-xs font-bold text-blue-100 mt-1 tracking-widest">[D] / [→]</span>
                  </button>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="p-12 text-center text-slate-600 thai-text">
            {dedupResults.reviewZone.length === 0
              ? 'ไม่มีรายการที่ต้องตรวจสอบเพิ่มเติม ยอดเยี่ยมมาก!'
              : `ตรวจครบทั้ง ${dedupResults.reviewZone.length} รายการแล้ว — กดดำเนินการต่อได้เลย`}
          </div>
        )}

        {reviewDecidedCount > 0 && (
          <div className="px-6 py-4 border-t border-slate-100 bg-slate-50/50 flex items-center gap-6 text-xs font-bold thai-text">
            <span className="text-emerald-800">ตัดสินว่าซ้ำ {reviewDecidedCounts.duplicate}</span>
            <span className="text-blue-800">ตัดสินว่าของใหม่ {reviewDecidedCounts.new}</span>
            <span className="text-slate-700">
              ยังไม่ตัดสิน {dedupResults.reviewZone.length - reviewDecidedCount} — จะไปรอที่แท็บตรวจหมวดหมู่ ในศูนย์ตรวจสอบข้อมูล
            </span>
          </div>
        )}
      </div>

      {/* Footer Actions */}
      <div className="flex items-center justify-between pt-8">
        <button
          onClick={onBack}
          className={`px-8 py-4 text-slate-700 hover:text-slate-900 font-bold text-sm rounded-xl transition-all thai-text ${FOCUS_RING}`}
        >
          ← ย้อนกลับ
        </button>

        <button
          onClick={() => onComplete([
            // ส่งผลที่แบ่งกลุ่มแล้วออกไป ไม่ใช่ข้อมูลดิบ
            // เดิมส่ง cleanedData กลับไปเฉยๆ ทำให้ผลตรวจของซ้ำถูกทิ้งทั้งหมด
            // ขั้นถัดไปจึงจัดหมวดสินค้าทุกตัวรวมทั้งตัวที่มีในสตอกอยู่แล้ว
            ...dedupResults.autoMerged,
            ...dedupResults.reviewZone,
            ...dedupResults.autoCreated,
          ])}
          className={`px-10 py-4 bg-slate-900 hover:bg-black text-white rounded-[2rem] font-black text-sm tracking-wide shadow-xl shadow-slate-900/20 transition-all active:scale-95 flex items-center gap-3 thai-text ${FOCUS_RING}`}
        >
          ดำเนินการต่อ: จัดหมวดหมู่
          <ArrowRightIcon className="w-5 h-5" aria-hidden="true" />
        </button>
      </div>
    </div>
  )
}
