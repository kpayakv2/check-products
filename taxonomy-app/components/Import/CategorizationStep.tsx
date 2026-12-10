'use client'

import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { TagsIcon, CheckCircleIcon, ArrowRightIcon, AlertTriangleIcon, CheckIcon, XIcon, ChevronDownIcon, ChevronUpIcon, WifiOffIcon, RefreshCwIcon } from 'lucide-react'
import { FOCUS_RING } from '@/components/ui/Modal'

import type { WizardItem } from '@/types/import'
import { wizardItemOriginalName } from '@/utils/wizard-item-name'

/** ขั้นนี้เติมค่าให้ครบทุกรายการก่อนแสดงผลเสมอ จึงบังคับให้มีจริงไม่ใช่ optional */
interface CategorySuggestion extends WizardItem {
  _cleaned_name: string
  _suggested_category: string
  _confidence: number
  _status: 'pending' | 'approve' | 'reject'
}

interface CategorizationStepProps {
  dedupedData: WizardItem[]
  onComplete: (categorized: WizardItem[]) => void
  onBack?: () => void
}

/** ทายหมวดไม่ได้ — ไม่มีหมวด ไม่มีความมั่นใจ จึงไปรอคนตรวจเสมอ (เดิมสุ่มหมวดและความมั่นใจปลอมขึ้นมา) */
const unclassified = (item: WizardItem): CategorySuggestion => ({
  ...item,
  _cleaned_name: item._cleaned_name ?? '',
  _suggested_category: 'ต้องตรวจสอบ',
  _confidence: 0,
  _status: 'pending',
  _source: 'mock',
})

export default function CategorizationStep({
  dedupedData,
  onComplete,
  onBack
}: CategorizationStepProps) {
  const [isProcessing, setIsProcessing] = useState(true)
  const [progress, setProgress] = useState(0)
  const [statusMsg, setStatusMsg] = useState('กำลังเชื่อมต่อระบบแนะนำอัจฉริยะ...')
  const [isMock, setIsMock] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [suggestions, setSuggestions] = useState<CategorySuggestion[]>([])
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set())
  const [expandedIds, setExpandedIds] = useState<Set<number>>(new Set())

  useEffect(() => {
    runCategorization()
  }, [dedupedData])

  const runCategorization = async () => {
    setIsProcessing(true)
    setProgress(5)
    setStatusMsg('กำลังเตรียมข้อมูลสินค้า...')
    setError(null)

    try {
      const apiBase = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000'
      const items = dedupedData.filter((item) => wizardItemOriginalName(item))

      setProgress(15)
      setStatusMsg(`กำลังวิเคราะห์หมวดหมู่สำหรับสินค้า ${items.length} รายการ...`)

      // Batch classify — ส่งทีละ 10 รายการ เพื่อไม่ให้ request หนักเกินไป
      const BATCH_SIZE = 10
      const results: CategorySuggestion[] = []
      
      for (let i = 0; i < items.length; i += BATCH_SIZE) {
        const batch = items.slice(i, i + BATCH_SIZE)
        
        // ส่ง parallel requests สำหรับ batch นี้
        const batchPromises = batch.map(async (item: any) => {
          // ชื่อเดิมในไฟล์ ไม่ใช่ชื่อที่ล้างแล้ว — โมเดลจัดหมวดเทรนจากชื่อดิบ (ดู wizardItemOriginalName)
          const productName = wizardItemOriginalName(item)
          try {
            const res = await fetch(`${apiBase}/api/classify/category`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ product_name: productName }),
              signal: AbortSignal.timeout(10000)
            })
            
            if (!res.ok) throw new Error(`${res.status}`)
            const data = await res.json()
            // backend บอกเองว่าเครื่องอนุมัติหมวดนี้ได้ไหม (สิทธิ์ที่วัดบนชุดทดสอบ) — หน้าเว็บไม่ตัดสินจากความมั่นใจเอง
            const autoApproved = data.auto_approve === true

            return {
              ...item,
              _suggested_category: data.category_name || 'ไม่ระบุ',
              _suggested_category_id: data.category_id,
              _confidence: typeof data.confidence === 'number' ? data.confidence : 0,
              _status: autoApproved ? ('approve' as const) : ('pending' as const),
              ...(autoApproved && { _category_auto_approved: true }),
              _source: 'backend' as const
            }
          } catch {
            return unclassified(item)
          }
        })

        const batchResults = await Promise.all(batchPromises)
        results.push(...batchResults)
        
        const pct = Math.round(15 + ((i + batch.length) / items.length) * 80)
        setProgress(pct)
        setStatusMsg(`จัดหมวดหมู่แล้ว ${Math.min(i + BATCH_SIZE, items.length)}/${items.length} รายการ...`)
      }

      setSuggestions(results)
      const mockCount = results.filter(r => r._source === 'mock').length
      if (mockCount > 0 && mockCount === results.length) {
        setIsMock(true)
      }
      setProgress(100)
    } catch (err: any) {
      console.warn('Backend categorization failed:', err.message)
      setError(err.message)
      setIsMock(true)
      setStatusMsg('Backend ไม่ตอบสนอง')
      setSuggestions(dedupedData.map(unclassified))
      setProgress(100)
    } finally {
      setTimeout(() => setIsProcessing(false), 300)
    }
  }


  const toggleSelection = (index: number) => {
    const newSelected = new Set(selectedIds)
    if (newSelected.has(index)) newSelected.delete(index)
    else newSelected.add(index)
    setSelectedIds(newSelected)
  }

  const toggleSelectAll = () => {
    if (selectedIds.size === suggestions.length) {
      setSelectedIds(new Set())
    } else {
      setSelectedIds(new Set(suggestions.map((_, i) => i)))
    }
  }

  const toggleExpanded = (index: number) => {
    const newExpanded = new Set(expandedIds)
    if (newExpanded.has(index)) newExpanded.delete(index)
    else newExpanded.add(index)
    setExpandedIds(newExpanded)
  }

  const handleBatchAction = (action: 'approve' | 'reject') => {
    setSuggestions(prev => prev.map((s, i) => 
      selectedIds.has(i) ? { ...s, _status: action } : s
    ))
    setSelectedIds(new Set())
  }

  const handleComplete = () => {
    onComplete(suggestions)
  }

  if (isProcessing) {
    return (
      <div className="flex flex-col items-center justify-center py-32 space-y-6" role="status" aria-live="polite">
        <div className="relative">
          <div className="w-24 h-24 border-4 border-indigo-100 border-t-indigo-600 rounded-full motion-safe:animate-spin"></div>
          <TagsIcon className="w-8 h-8 text-indigo-600 absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 motion-safe:animate-pulse" aria-hidden="true" />
        </div>
        <div className="text-center space-y-3 w-80">
          <h3 className="text-xl font-bold text-slate-800 thai-text">กำลังวิเคราะห์จัดหมวดหมู่อัจฉริยะ...</h3>
          <p className="text-slate-600 thai-text text-sm">{statusMsg}</p>
          <div 
            className="w-full bg-slate-100 rounded-full h-2"
            role="progressbar"
            aria-valuenow={progress}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="ความคืบหน้าการวิเคราะห์จัดหมวดหมู่อัจฉริยะ"
          >
            <motion.div 
              className="h-2 bg-gradient-to-r from-indigo-500 to-purple-500 rounded-full"
              initial={{ width: 0 }}
              animate={{ width: `${progress}%` }}
              transition={{ duration: 0.4 }}
            />
          </div>
          <p className="text-xs font-bold text-slate-600">{progress}%</p>
        </div>
      </div>
    )
  }

  const pendingCount = suggestions.filter(s => s._status === 'pending').length
  const autoApprovedCount = suggestions.filter(s => s._category_auto_approved && s._status !== 'reject').length
  const highConfidenceCount = suggestions.filter(s => s._confidence >= 0.8).length

  return (
    <div className="max-w-6xl mx-auto space-y-8 pb-20">
      {/* Source Badge */}
      {isMock && (
        <div className="bg-amber-50 border border-amber-200 rounded-2xl p-4 flex items-center gap-3">
          <WifiOffIcon className="w-5 h-5 text-amber-700 shrink-0" aria-hidden="true" />
          <div className="flex-1">
            <p className="font-bold text-amber-900 thai-text text-sm">ระบบประมวลผลอัจฉริยะไม่พร้อมใช้งาน</p>
            <p className="text-amber-800 text-xs thai-text">{error} — ยังไม่มีหมวดแนะนำ ทุกรายการรอคนตรวจที่หน้า Verify</p>
          </div>
          <button 
            onClick={runCategorization}
            className={`flex items-center gap-1 text-amber-900 text-sm font-bold hover:text-amber-950 transition-colors px-2 py-1 rounded-lg ${FOCUS_RING}`}
          >
            <RefreshCwIcon className="w-4 h-4" aria-hidden="true" /> ลองใหม่
          </button>
        </div>
      )}

      {/* Header Info */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-3xl font-black text-slate-900 tracking-tight font-noto-sans-thai mb-2 flex items-center gap-3">
            <TagsIcon className="w-8 h-8 text-indigo-600" aria-hidden="true" />
            รีวิวการจัดหมวดหมู่ (Categorization Review)
          </h2>
          <p className="text-slate-600 font-medium thai-text">ตรวจสอบและยืนยันหมวดหมู่ที่ระบบแนะนำ{!isMock && ' — ข้อมูลจากระบบวิเคราะห์จริง'}</p>
          {autoApprovedCount > 0 && (
            <div className="mt-1 thai-text">
              <p className="text-emerald-800 text-sm font-bold">ML อนุมัติหมวดเอง {autoApprovedCount} รายการ</p>
              <p className="text-slate-600 text-xs">กดปฏิเสธรายการไหน รายการนั้นจะไปรอคนตรวจที่หน้า Verify แทน</p>
            </div>
          )}
        </div>
        <div className="flex gap-4">
          <div className="bg-indigo-50 border border-indigo-100 px-6 py-3 rounded-2xl text-center">
            <div className="text-2xl font-black text-indigo-700">{suggestions.length}</div>
            <div className="text-xs font-bold text-indigo-900 uppercase tracking-widest thai-text">ทั้งหมด</div>
          </div>
          <div className="bg-emerald-50 border border-emerald-100 px-6 py-3 rounded-2xl text-center">
            <div className="text-2xl font-black text-emerald-700">{highConfidenceCount}</div>
            <div className="text-xs font-bold text-emerald-900 uppercase tracking-widest thai-text">มั่นใจสูง</div>
          </div>
          <div className="bg-amber-50 border border-amber-100 px-6 py-3 rounded-2xl text-center">
            <div className="text-2xl font-black text-amber-700">{pendingCount}</div>
            <div className="text-xs font-bold text-amber-900 uppercase tracking-widest thai-text">รอตรวจสอบ</div>
          </div>
        </div>
      </div>

      {/* Batch Actions */}
      <div className="flex items-center justify-between bg-slate-50 p-4 rounded-2xl border border-slate-200">
        <label className="flex items-center space-x-3 cursor-pointer">
          <input
            type="checkbox"
            checked={selectedIds.size === suggestions.length && suggestions.length > 0}
            onChange={toggleSelectAll}
            aria-label="เลือกสินค้าทั้งหมด"
            className="w-5 h-5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
          />
          <span className="font-bold text-slate-700 thai-text">
            เลือกทั้งหมด ({selectedIds.size}/{suggestions.length})
          </span>
        </label>

        <AnimatePresence>
          {selectedIds.size > 0 && (
            <motion.div 
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: 20 }}
              className="flex items-center gap-3"
            >
              <button
                onClick={() => handleBatchAction('approve')}
                className={`px-6 py-2 bg-emerald-700 text-white rounded-xl hover:bg-emerald-800 font-bold transition-colors flex items-center gap-2 shadow-lg shadow-emerald-700/20 ${FOCUS_RING}`}
              >
                <CheckIcon className="w-5 h-5" aria-hidden="true" />
                <span className="thai-text">อนุมัติ ({selectedIds.size})</span>
              </button>
              
              <button
                onClick={() => handleBatchAction('reject')}
                className={`px-6 py-2 bg-rose-700 text-white rounded-xl hover:bg-rose-800 font-bold transition-colors flex items-center gap-2 shadow-lg shadow-rose-700/20 ${FOCUS_RING}`}
              >
                <XIcon className="w-5 h-5" aria-hidden="true" />
                <span className="thai-text">ปฏิเสธ ({selectedIds.size})</span>
              </button>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* List */}
      <div className="space-y-4 max-h-[600px] overflow-y-auto pr-2 pb-4">
        {suggestions.map((suggestion, index) => (
          <div
            key={index}
            className={`bg-white border-2 rounded-2xl transition-all ${
              suggestion._status === 'approve' 
                ? 'border-emerald-200 bg-emerald-50/30' 
                : suggestion._status === 'reject'
                ? 'border-rose-200 bg-rose-50/30'
                : selectedIds.has(index) 
                  ? 'border-indigo-300 shadow-md ring-4 ring-indigo-500/10' 
                  : 'border-slate-100 hover:border-slate-300'
            }`}
          >
            <div className="p-5 flex items-center gap-6">
              <input
                type="checkbox"
                checked={selectedIds.has(index)}
                onChange={() => toggleSelection(index)}
                aria-label={`เลือก ${suggestion._cleaned_name}`}
                className="w-6 h-6 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500 cursor-pointer"
              />
              
              <div className="flex-1 min-w-0 grid grid-cols-12 gap-4 items-center">
                <div className="col-span-5">
                  <h3 className="text-lg font-bold text-slate-800 truncate thai-text">
                    {suggestion._cleaned_name}
                  </h3>
                  <p className="text-sm text-slate-600 truncate thai-text mt-1">{typeof suggestion.description === 'string' && suggestion.description ? suggestion.description : 'ไม่มีรายละเอียด'}</p>
                </div>
                
                <div className="col-span-5">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-bold text-slate-700 thai-text">หมวดหมู่แนะนำ:</span>
                    <span className="font-bold text-indigo-900 bg-indigo-50 border border-indigo-100 px-3 py-1 rounded-lg thai-text">
                      {suggestion._suggested_category}
                    </span>
                  </div>
                </div>

                <div className="col-span-2 text-right">
                  <span className={`px-3 py-1.5 text-xs font-bold rounded-full inline-block min-w-[70px] text-center ${
                    suggestion._confidence >= 0.8 ? 'bg-emerald-100 text-emerald-900 border border-emerald-200' :
                    suggestion._confidence >= 0.6 ? 'bg-amber-100 text-amber-900 border border-amber-200' :
                    'bg-rose-100 text-rose-900 border border-rose-200'
                  }`}>
                    {Math.round(suggestion._confidence * 100)}%
                  </span>
                </div>
              </div>

              {suggestion._status !== 'pending' && (
                <div className="pl-4 border-l-2 border-slate-100">
                  {suggestion._status === 'approve' ? (
                    <div className="flex items-center gap-1 text-emerald-900 font-bold text-sm bg-emerald-50 border border-emerald-200 px-3 py-1.5 rounded-xl">
                      <CheckCircleIcon className="w-5 h-5 text-emerald-700" aria-hidden="true" /> อนุมัติ
                    </div>
                  ) : (
                    <div className="flex items-center gap-1 text-rose-900 font-bold text-sm bg-rose-50 border border-rose-200 px-3 py-1.5 rounded-xl">
                      <XIcon className="w-5 h-5 text-rose-700" aria-hidden="true" /> ปฏิเสธ
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Footer Actions */}
      <div className="flex items-center justify-between pt-8 border-t border-slate-100">
        <button
          onClick={onBack}
          className={`px-8 py-4 text-slate-700 hover:text-slate-900 font-bold text-sm rounded-xl transition-all thai-text ${FOCUS_RING}`}
        >
          ← ย้อนกลับ
        </button>

        <button
          onClick={handleComplete}
          className={`px-10 py-4 bg-indigo-700 hover:bg-indigo-800 text-white rounded-[2rem] font-black text-sm tracking-wide shadow-xl shadow-indigo-700/30 transition-all active:scale-95 flex items-center gap-3 thai-text ${FOCUS_RING}`}
        >
          สรุปผลและนำเข้าคลังข้อมูล
          <ArrowRightIcon className="w-5 h-5" aria-hidden="true" />
        </button>
      </div>
    </div>
  )
}
