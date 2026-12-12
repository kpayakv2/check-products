'use client'

import { useState, useCallback, useMemo, useEffect, useRef } from 'react'
import { 
  CheckCircle, 
  XCircle, 
  AlertCircle, 
  RefreshCcwIcon,
  SparklesIcon,
  ScaleIcon,
  CheckIcon,
  DatabaseIcon,
  SlidersIcon,
  Tag,
  Zap,
  AlertTriangle,
  BotIcon,
  HelpCircleIcon,
  LightbulbIcon,
  ArrowLeftIcon,
  ArrowRightIcon,
  ShieldCheckIcon,
  type LucideIcon
} from 'lucide-react'
import { motion } from 'framer-motion'
import { toast } from 'react-hot-toast'
import Modal, { FOCUS_RING } from '@/components/ui/Modal'
import type { SimilarityResolveInput, InternalDuplicatePair, ScanInternalResponse } from '@/types'

interface WorkflowStep {
  id: number
  name: string
  description: string
  status: 'pending' | 'processing' | 'completed' | 'error'
  count?: number
}

type InternalPair = InternalDuplicatePair & {
  price_a?: number | null
  price_b?: number | null
  cost_a?: number | null
  cost_b?: number | null
  barcode_a?: string | null
  barcode_b?: string | null
  warnings_a?: string[]
  warnings_b?: string[]
}
type AgentFilter = 'all' | 'actionable' | 'duplicate' | 'uncertain' | 'different'

// ป้ายผลวินิจฉัยของ AI Agent — ตารางจอกว้างกับการ์ดจอแคบใช้ร่วมกัน
type VerdictLabel = { text: string; cls: string; icon: LucideIcon }

function agentLabelOf(pair: InternalPair): VerdictLabel | null {
  if (pair.agent_verdict === 'duplicate') return { icon: BotIcon, text: 'ยืนยันซ้ำ', cls: 'bg-rose-100 text-rose-800 border-rose-300' }
  if (pair.agent_verdict === 'different') return { icon: CheckIcon, text: 'คนละสินค้า', cls: 'bg-emerald-100 text-emerald-800 border-emerald-300' }
  if (pair.agent_verdict === 'uncertain') return { icon: HelpCircleIcon, text: 'ก้ำกึ่ง', cls: 'bg-amber-100 text-amber-900 border-amber-300' }
  return null
}

function mlLabelOf(pair: InternalPair): VerdictLabel {
  return pair.ml_prediction === 'similar'
    ? { icon: AlertTriangle, text: 'อาจซ้ำกัน', cls: 'bg-rose-100 text-rose-800 border-rose-300' }
    : { icon: LightbulbIcon, text: 'อาจแตกต่าง', cls: 'bg-amber-100 text-amber-900 border-amber-300' }
}

function formatMoney(v?: number | null): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${v.toLocaleString('th-TH', { minimumFractionDigits: 0, maximumFractionDigits: 2 })} ฿`
}

function formatWarningLabel(code: string): string {
  if (code === 'cost_exceeds_price') return 'ต้นทุนสูงกว่าราคาขาย'
  if (code === 'barcode_suspect') return 'บาร์โค้ดผิดรูปแบบ/สั้นผิดปกติ'
  if (code === 'barcode_non_ean13') return 'บาร์โค้ดไม่ใช่ EAN-13'
  return code
}

function getMergeConflictReasons(pair: InternalPair): string[] {
  const reasons: string[] = []
  const barcodeA = pair.barcode_a?.trim()
  const barcodeB = pair.barcode_b?.trim()
  if (barcodeA && barcodeB && barcodeA !== barcodeB) {
    reasons.push(`บาร์โค้ดต่างกัน (${barcodeA} ≠ ${barcodeB})`)
  }
  if (
    pair.price_a !== null && pair.price_a !== undefined &&
    pair.price_b !== null && pair.price_b !== undefined &&
    pair.price_a !== pair.price_b
  ) {
    reasons.push(`ราคาขายต่างกัน (${formatMoney(pair.price_a)} ≠ ${formatMoney(pair.price_b)})`)
  }
  return reasons
}

export default function DeduplicationTab({ onComplete }: { onComplete?: () => void }) {
  // Common states
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [currentStep, setCurrentStep] = useState(1)
  const [fallbackWarning, setFallbackWarning] = useState<{ active: boolean, messages: string[] } | null>(null)

  // Internal Deduplication states
  const [internalPairs, setInternalPairs] = useState<InternalPair[]>([])
  const [auditList, setAuditList] = useState<InternalPair[]>([])
  const [scanTaskId, setScanTaskId] = useState<string | null>(null)
  const [scanProgress, setScanProgress] = useState<number>(0)
  const [scanStatusText, setScanStatusText] = useState<string>('')
  const pollingIntervalRef = useRef<NodeJS.Timeout | null>(null)
  const [totalScanned, setTotalScanned] = useState(0)
  const [scanThreshold, setScanThreshold] = useState(0.90)
  const [scanLimit, setScanLimit] = useState(100)
  const [internalCurrentIndex, setInternalCurrentIndex] = useState(0)
  const [resolvedCount, setResolvedCount] = useState({ merged: 0, kept: 0 })
  const [scanSummary, setScanSummary] = useState<ScanInternalResponse | null>(null)
  const [agentFilter, setAgentFilter] = useState<AgentFilter>('all')
  const [pendingMergeSide, setPendingMergeSide] = useState<'a' | 'b' | null>(null)

  const filteredPairs = useMemo(() => {
    if (agentFilter === 'all') return internalPairs
    if (agentFilter === 'actionable') {
      return internalPairs.filter(
        p => p.agent_verdict === 'duplicate' || p.agent_verdict === 'uncertain' || !p.agent_verdict
      )
    }
    if (agentFilter === 'uncertain') {
      return internalPairs.filter(p => p.agent_verdict === 'uncertain' || !p.agent_verdict)
    }
    return internalPairs.filter(p => p.agent_verdict === agentFilter)
  }, [internalPairs, agentFilter])

  const agentCountsInView = useMemo(() => {
    const duplicate = internalPairs.filter(p => p.agent_verdict === 'duplicate').length
    const different = internalPairs.filter(p => p.agent_verdict === 'different').length
    const uncertain = internalPairs.filter(p => p.agent_verdict === 'uncertain' || !p.agent_verdict).length
    return {
      all: internalPairs.length,
      actionable: duplicate + uncertain,
      duplicate,
      uncertain,
      different,
    }
  }, [internalPairs])

  // ML ไม่ซ่อนคู่จากคน (ตั๋ว 02) และไม่ผลักคู่ลงท้ายคิวเพดาน limit อีก (ตั๋ว 06)
  // คู่ที่ ML เดาว่าคนละชิ้นยังอยู่ในคิวตามลำดับคะแนนความคล้าย แค่ติดป้ายให้คนเห็น
  const startAudit = useCallback(() => {
    setAuditList(filteredPairs);
    setInternalCurrentIndex(0);

    if (filteredPairs.length > 0) {
      setCurrentStep(4);
      toast.success(`เริ่มต้นสะสางข้อมูลซ้ำจำนวน ${filteredPairs.length} คู่`);
    } else {
      setCurrentStep(5);
    }
  }, [filteredPairs]);

  const workflowSteps = useMemo<WorkflowStep[]>(() => {
    return [
      { id: 1, name: 'System Scan', description: 'Scan Database Baseline', status: currentStep > 1 ? 'completed' : currentStep === 1 ? 'processing' : 'pending' },
      { id: 2, name: 'AI Analyze', description: 'Calculating Similarities', status: currentStep > 2 ? 'completed' : currentStep === 2 ? 'processing' : 'pending' },
      { id: 3, name: 'Scan Preview', description: 'Overview & Report', status: currentStep > 3 ? 'completed' : currentStep === 3 ? 'processing' : 'pending' },
      { id: 4, name: 'Database Audit', description: 'Audit & Resolve Pairs', status: currentStep > 4 ? 'completed' : currentStep === 4 ? 'processing' : 'pending' },
      { id: 5, name: 'Audit Summary', description: 'Results & Catalog Health', status: currentStep === 5 ? 'processing' : 'pending' }
    ]
  }, [currentStep])

  // --- INTERNAL DEDUPLICATION UTILITIES ---
  // Cleanup polling interval on unmount
  useEffect(() => {
    return () => {
      if (pollingIntervalRef.current) {
        clearInterval(pollingIntervalRef.current)
      }
    }
  }, [])

  const scanInternalCatalog = useCallback(async (limitOverride?: number) => {
    const limit = limitOverride ?? scanLimit
    if (limitOverride !== undefined) setScanLimit(limitOverride)
    setScanSummary(null)
    setAgentFilter('all')
    setLoading(true)
    setError(null)
    setCurrentStep(2)
    setInternalCurrentIndex(0)
    setResolvedCount({ merged: 0, kept: 0 })
    setFallbackWarning(null)
    setScanProgress(0)
    setScanStatusText('กำลังส่งข้อมูลการสแกนและตรวจสอบคิวงาน...')
    
    // Clear any existing polling
    if (pollingIntervalRef.current) {
      clearInterval(pollingIntervalRef.current)
    }
    
    try {
      const apiBase = process.env.NEXT_PUBLIC_API_URL || '/api/fastapi'
      const response = await fetch(`${apiBase}/api/v1/match/scan-internal`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          threshold: scanThreshold,
          limit
        })
      })

      if (!response.ok) {
        const errText = await response.text()
        throw new Error(`Failed to start scan: ${response.status} - ${errText}`)
      }

      const startData = await response.json()
      const taskId = startData.task_id
      setScanTaskId(taskId)
      setScanStatusText('เริ่มการตรวจสอบในเบื้องหลังเรียบร้อยแล้ว...')
      
      // Start Polling
      pollingIntervalRef.current = setInterval(async () => {
        try {
          const statusRes = await fetch(`${apiBase}/api/v1/match/scan-internal/status/${taskId}`)
          if (!statusRes.ok) {
            throw new Error(`Failed to fetch status: ${statusRes.status}`)
          }
          const statusData = await statusRes.json()
          setScanProgress(statusData.progress || 0)
          setScanStatusText(statusData.message || 'กำลังสแกน...')
          
          if (statusData.status === 'completed') {
            if (pollingIntervalRef.current) {
              clearInterval(pollingIntervalRef.current)
              pollingIntervalRef.current = null
            }
            const data: ScanInternalResponse = statusData.result
            setScanSummary(data)
            setTotalScanned(data.total_scanned)
            setInternalPairs(data.results || [])
            
            if (data.fallback_active) {
              setFallbackWarning({ active: true, messages: data.system_warnings || [] })
              setCurrentStep(3)
              setLoading(false)
              return
            }
            
            // If pairs found, go to Scan Preview (step 3), else go straight to summary (step 5)
            if (data.results && data.results.length > 0) {
              setCurrentStep(3)
              toast.success(`สแกนเสร็จสิ้น! พบคู่สินค้าที่น่าสงสัย ${data.pairs_found} คู่`)
            } else {
              setCurrentStep(5)
              toast.success('ยอดเยี่ยมมาก! ไม่พบสินค้าซ้ำเชิงเวกเตอร์ในระบบเดิมเลย!')
            }
            setLoading(false)
          } else if (statusData.status === 'failed') {
            if (pollingIntervalRef.current) {
              clearInterval(pollingIntervalRef.current)
              pollingIntervalRef.current = null
            }
            setError(statusData.error || 'การสแกนความซ้ำซ้อนภายในคลังล้มเหลว')
            setCurrentStep(1)
            toast.error('การประมวลผลสแกนล้มเหลว')
            setLoading(false)
          }
        } catch (pollErr) {
          if (pollingIntervalRef.current) {
            clearInterval(pollingIntervalRef.current)
            pollingIntervalRef.current = null
          }
          setError(pollErr instanceof Error ? pollErr.message : 'เกิดข้อผิดพลาดในการดึงสถานะ')
          setCurrentStep(1)
          toast.error('การเชื่อมต่อกับเซิร์ฟเวอร์สแกนถูกตัดขาด')
          setLoading(false)
        }
      }, 2000)
      
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Internal scan failed')
      setCurrentStep(1)
      toast.error('เกิดข้อผิดพลาดในการเชื่อมต่อเซิร์ฟเวอร์สแกน')
      setLoading(false)
    }
  }, [scanThreshold, scanLimit])

  const triggerMLRetrain = useCallback(async () => {
    setLoading(true)
    try {
      const apiBase = process.env.NEXT_PUBLIC_API_URL || '/api/fastapi'
      const response = await fetch(`${apiBase}/api/v1/learn/retrain`, {
        method: 'POST',
      })
      if (!response.ok) {
        const errJson = await response.json().catch(() => null)
        throw new Error(errJson?.detail || `Error: ${response.status}`)
      }
      const payload = await response.json()
      // ไม่ผ่านด่านวัดผล = ยังใช้โมเดลเดิม ห้ามบอกว่าสอนสำเร็จ
      if (payload.status === 'kept_current') {
        toast(payload.message || 'โมเดลใหม่ยังไม่ดีกว่าเดิม จึงใช้โมเดลเดิมต่อ')
        return
      }
      toast.success('สอน AI สำเร็จ! โมเดลเรียนรู้การแยกแยะสินค้าซ้ำจากประวัติการรีวิวแล้ว')
    } catch (err) {
      toast.error('ไม่สามารถสอน AI ได้: ' + (err instanceof Error ? err.message : String(err)))
    } finally {
      setLoading(false)
    }
  }, [])

  const resolveInternalPair = useCallback(async (action: 'merge' | 'keep_both', keepSide?: 'a' | 'b') => {
    const pair = auditList[internalCurrentIndex]
    if (!pair) return

    setLoading(true)
    try {
      const keepId = action === 'merge' ? (keepSide === 'a' ? pair.id_a : pair.id_b) : undefined
      const payload: SimilarityResolveInput = {
        action,
        id_a: pair.id_a,
        id_b: pair.id_b,
        keep_id: keepId,
        similarity: pair.similarity,
        // pydantic ส่ง null ได้ แต่ route resolve รับแค่ค่าที่มีหรือไม่ส่งเลย
        ml_prediction: pair.ml_prediction ?? undefined,
        confidence: pair.confidence ?? undefined
      }
      const response = await fetch('/api/similarity/resolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      })

      if (!response.ok) {
        const errJson = await response.json()
        throw new Error(errJson.error || 'Failed to resolve duplicate')
      }

      // Success
      toast.success(
        action === 'merge' 
          ? `ยุบรวมสำเร็จ! อนุมัติ: ${keepSide === 'a' ? pair.name_a : pair.name_b}` 
          : 'บันทึกเรียบร้อย: ยืนยันเป็นคนละสินค้ากัน'
      )

      // Update counters
      setResolvedCount(prev => ({
        merged: prev.merged + (action === 'merge' ? 1 : 0),
        kept: prev.kept + (action === 'keep_both' ? 1 : 0)
      }))

      // Move forward
      if (internalCurrentIndex < auditList.length - 1) {
        setInternalCurrentIndex(prev => prev + 1)
      } else {
        setCurrentStep(5) // Move to summary (Step 5) when complete
      }

    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'เกิดข้อผิดพลาดในการสะสาง')
    } finally {
      setLoading(false)
    }
  }, [auditList, internalCurrentIndex])

  const requestMerge = useCallback((keepSide: 'a' | 'b') => {
    const pair = auditList[internalCurrentIndex]
    if (!pair) return
    if (getMergeConflictReasons(pair).length > 0) {
      setPendingMergeSide(keepSide)
      return
    }
    void resolveInternalPair('merge', keepSide)
  }, [auditList, internalCurrentIndex, resolveInternalPair])

  // Keyboard shortcuts listener for Internal Catalog Review
  useEffect(() => {
    if (currentStep !== 4 || !auditList[internalCurrentIndex]) return

    const handleKeyDown = (e: KeyboardEvent) => {
      // Avoid triggering when loading, confirming modal, or typing in inputs/textareas
      if (loading || pendingMergeSide !== null) return
      
      if (document.activeElement?.tagName === 'INPUT' || document.activeElement?.tagName === 'TEXTAREA') {
        return
      }

      const key = e.key.toLowerCase()
      const code = e.code

      if (code === 'KeyA' || code === 'ArrowLeft' || key === 'a' || key === 'ฟ' || key === 'ฤ') {
        e.preventDefault()
        requestMerge('a')
      } else if (code === 'KeyD' || code === 'ArrowRight' || key === 'd' || key === 'ก' || key === 'ฏ') {
        e.preventDefault()
        requestMerge('b')
      } else if (code === 'KeyS' || code === 'ArrowDown' || key === 's' || key === 'ห' || key === 'ฆ') {
        e.preventDefault()
        void resolveInternalPair('keep_both')
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [currentStep, auditList, internalCurrentIndex, loading, pendingMergeSide, requestMerge, resolveInternalPair])

  return (
    <div className="h-full bg-gray-50 font-sans flex flex-col overflow-hidden">
      <div className="flex-1 overflow-x-hidden overflow-y-auto p-4 sm:p-6 lg:p-8 relative">
        {/* Decorative Background Elements */}
        <div className="max-w-7xl mx-auto relative z-10">
          {/* Workflow Stepper */}
          <div className="premium-card p-4 sm:p-6 lg:p-10 mb-6 lg:mb-12 bg-white border-slate-200 overflow-hidden">
             <div className="relative flex items-center justify-between">
                <div className="absolute top-5 sm:top-6 left-0 right-0 h-1 bg-slate-100 rounded-full overflow-hidden">
                   <motion.div 
                      initial={{ width: 0 }}
                      animate={{ width: `${((currentStep - 1) / (workflowSteps.length - 1)) * 100}%` }}
                      className="h-full bg-indigo-500 shadow-[0_0_12px_rgba(99,102,241,0.5)]"
                   />
                </div>
                {workflowSteps.map((step) => (
                   <div key={step.id} className="relative z-10 flex flex-col items-center group">
                      <div className={`w-10 h-10 sm:w-14 sm:h-14 rounded-2xl flex items-center justify-center border-4 transition-all duration-500 ${
                         currentStep > step.id ? 'bg-emerald-500 border-white text-white shadow-lg shadow-emerald-200 rotate-[360deg]' :
                         currentStep === step.id ? 'bg-indigo-600 border-white text-white shadow-xl shadow-indigo-200 scale-110' :
                         'bg-white border-slate-50 text-slate-300'
                      }`}>
                         {currentStep > step.id ? <CheckCircle className="w-6 h-6" /> : <span className="text-lg font-black">{step.id}</span>}
                      </div>
                      <div className="mt-4 text-center hidden sm:block">
                         <h4 className={`text-sm font-black uppercase tracking-[0.15em] mb-1 transition-colors ${currentStep >= step.id ? 'text-slate-900' : 'text-slate-300'}`}>
                            {step.name}
                         </h4>
                         <p className="text-sm font-bold text-slate-600 uppercase tracking-widest">
                            {step.description}
                         </p>
                      </div>
                   </div>
                ))}
             </div>
             {/* จอแคบมีที่ให้แค่ตัวเลข จึงบอกชื่อขั้นปัจจุบันไว้บรรทัดเดียว */}
             <p className="sm:hidden mt-4 text-sm font-bold text-slate-900 text-center">
                ขั้นที่ {currentStep}/{workflowSteps.length} · {workflowSteps[currentStep - 1]?.name}
             </p>
          </div>

          {error && (
            <div className="premium-card p-6 border-rose-100 bg-rose-50/50 mb-12 flex items-center gap-4 text-rose-600 thai-text">
               <AlertCircle className="w-6 h-6 flex-shrink-0" />
               <div>
                  <p className="font-black text-sm uppercase">พบข้อผิดพลาดในระบบ</p>
                  <p className="text-sm font-medium mt-1">{error}</p>
               </div>
            </div>
          )}

          {/* Main Action Zone */}
          <div className="mb-16">
            {currentStep === 1 && (
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
                 {/* Left Settings Panel */}
                 <div className="premium-card p-8 bg-white border-slate-200 h-fit">
                    <div className="flex items-center gap-3 mb-6 pb-4 border-b border-slate-100">
                       <SlidersIcon className="w-5 h-5 text-indigo-600" />
                       <h3 className="text-base font-black text-slate-900 uppercase tracking-wider">เกณฑ์ความคล่องตัว</h3>
                    </div>

                    <div className="space-y-8">
                       {/* Threshold slider */}
                       <div className="space-y-2">
                          <div className="flex justify-between items-baseline">
                             <label htmlFor="dedup-threshold-slider" className="text-sm font-bold text-slate-700 uppercase tracking-wider">Similarity Threshold</label>
                             <span className="text-sm font-black text-indigo-600">{(scanThreshold * 100).toFixed(0)}%</span>
                          </div>
                          <input 
                             id="dedup-threshold-slider"
                             type="range" 
                             min="0.80" 
                             max="1.00" 
                             step="0.01" 
                             value={scanThreshold} 
                             onChange={(e) => setScanThreshold(parseFloat(e.target.value))}
                             aria-valuemin={0.80}
                             aria-valuemax={1.00}
                             aria-valuenow={scanThreshold}
                             aria-valuetext={`${(scanThreshold * 100).toFixed(0)}%`}
                             className={`w-full h-11 cursor-pointer accent-indigo-600 ${FOCUS_RING}`}
                          />
                          <p className="text-sm text-slate-600 font-medium leading-normal thai-text">
                             ค่าความเหมือนของเวกเตอร์ที่ยอมให้จับเป็นคู่ซ้ำ (แนะนำ 90–92%)
                          </p>
                       </div>

                       {/* Limit Input */}
                       <div className="space-y-2">
                          <div className="flex justify-between items-baseline">
                             <label htmlFor="dedup-limit-slider" className="text-sm font-bold text-slate-700 uppercase tracking-wider">Audit Limit</label>
                             <span className="text-sm font-black text-indigo-600">{scanLimit} คู่</span>
                          </div>
                          <input 
                             id="dedup-limit-slider"
                             type="range" 
                             min="10" 
                             max="500" 
                             step="10" 
                             value={scanLimit} 
                             onChange={(e) => setScanLimit(parseInt(e.target.value))}
                             aria-valuemin={10}
                             aria-valuemax={500}
                             aria-valuenow={scanLimit}
                             aria-valuetext={`${scanLimit} คู่`}
                             className={`w-full h-11 cursor-pointer accent-indigo-600 ${FOCUS_RING}`}
                          />
                          <p className="text-sm text-slate-600 font-medium leading-normal thai-text">
                             จำนวนคู่สูงสุดที่จะนำขึ้นมาตรวจสอบในรอบการรันนี้
                          </p>
                       </div>
                    </div>
                 </div>

                 {/* Right Scan Action Panel */}
                 <div className="lg:col-span-2 premium-card p-12 bg-white border-slate-200 text-center flex flex-col items-center justify-center">
                    <div className="w-20 h-20 rounded-3xl bg-indigo-600 text-white flex items-center justify-center mb-8 shadow-2xl shadow-indigo-100">
                       <ScaleIcon className="w-10 h-10 motion-safe:animate-pulse" aria-hidden="true" />
                    </div>
                    <h3 className="text-2xl font-black text-slate-900 mb-3 uppercase tracking-tight thai-text">เริ่มสแกนตรวจสอบความซ้ำซ้อนภายในคลังสินค้า</h3>
                    <p className="text-sm font-bold text-slate-600 uppercase tracking-wider mb-10 leading-relaxed max-w-md">
                       ระบบจะคำนวณเวกเตอร์ความคล้ายคลึงเชิงความหมายแบบคู่ขนานบน NumPy กับสินค้าทุกรายการในสตอก
                    </p>

                    <button 
                      type="button"
                      onClick={() => scanInternalCatalog()}
                      className={`btn-premium w-full max-w-sm px-16 py-6 text-lg group h-auto mb-4 ${FOCUS_RING}`}
                    >
                       <Zap className="w-5 h-5 mr-3 motion-safe:group-hover:animate-bounce" aria-hidden="true" />
                       <span className="thai-text uppercase tracking-widest font-black">เริ่มการสแกนหาของซ้ำเชิงลึก</span>
                    </button>
                    
                    <button 
                      type="button"
                      onClick={triggerMLRetrain} 
                      className={`btn-premium-secondary w-full max-w-sm px-10 py-4 text-sm group h-auto bg-emerald-50 text-emerald-800 border-emerald-300 hover:bg-emerald-100 hover:border-emerald-400 ${FOCUS_RING}`}
                    >
                       <SparklesIcon className="w-4 h-4 mr-2 group-hover:rotate-12 transition-transform" aria-hidden="true" />
                       <span className="thai-text uppercase tracking-widest font-black">เริ่มสอน AI จากประวัติ (Retrain Model)</span>
                    </button>
                 </div>
              </div>
            )}

            {currentStep === 2 && (
              <div 
                aria-live="polite"
                aria-atomic="true"
                className="premium-card p-24 text-center flex flex-col items-center justify-center bg-white border-slate-200"
              >
                <div className="w-24 h-24 relative flex items-center justify-center mb-8">
                  <div className="absolute inset-0 border-4 border-indigo-100 rounded-full motion-safe:animate-pulse" />
                  <div className="absolute inset-0 border-4 border-indigo-600 rounded-full border-t-transparent motion-safe:animate-spin" />
                  <span className="absolute text-base font-black text-indigo-700">{scanProgress}%</span>
                </div>
                
                <h3 className="text-2xl font-black text-slate-900 thai-text uppercase tracking-tight mb-6">
                  {scanStatusText || 'กำลังสแกนคลังสินค้า...'}
                </h3>
                
                {/* Progress Bar Container */}
                <div 
                  role="progressbar"
                  aria-valuenow={scanProgress}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-label="ความคืบหน้าการสแกนหาสินค้าซ้ำ"
                  className="w-full max-w-md bg-slate-200 rounded-full h-4 overflow-hidden p-0.5 border border-slate-300 shadow-inner mb-3"
                >
                  <div 
                    className="bg-indigo-600 h-full rounded-full transition-all duration-500 ease-out shadow-lg"
                    style={{ width: `${scanProgress}%` }}
                  />
                </div>
                
                <p className="text-sm font-bold text-slate-600 mt-2 uppercase tracking-wider">
                  กำลังสแกนและประมวลผลความคล้ายคลึงของข้อมูลสินค้า...
                </p>
              </div>
            )}

            {currentStep === 3 && fallbackWarning?.active && (
              <div 
                role="dialog"
                aria-modal="true"
                aria-labelledby="fallback-modal-title"
                className="fixed inset-0 z-50 bg-slate-900/60 backdrop-blur-sm flex items-center justify-center p-4"
              >
                 <div className="bg-white rounded-3xl p-8 max-w-lg w-full shadow-2xl border border-amber-200 relative overflow-hidden">
                    <div className="w-16 h-16 bg-amber-100 rounded-2xl flex items-center justify-center mb-6 border border-amber-200">
                       <AlertCircle className="w-8 h-8 text-amber-700" aria-hidden="true" />
                    </div>
                    
                    <h3 id="fallback-modal-title" className="text-2xl font-black text-slate-900 mb-2 thai-text uppercase tracking-tight">ระบบ AI ไม่พร้อมใช้งาน</h3>
                    <p className="text-slate-700 thai-text text-sm mb-4 leading-relaxed font-medium">
                       ระบบพบปัญหาในการเชื่อมต่อกับ Machine Learning Model หลัก (Batch Inference) หรือโมเดลยังไม่ได้รับการเทรน
                    </p>
                    
                    <div className="bg-amber-50 rounded-xl p-4 mb-8 border border-amber-200">
                       <p className="text-sm font-black text-amber-900 uppercase tracking-wider mb-2">ข้อความจากระบบ (System Warning):</p>
                       <ul className="list-disc list-inside text-sm text-amber-800 thai-text">
                          {fallbackWarning.messages.map((msg, i) => (
                             <li key={i}>{msg}</li>
                          ))}
                       </ul>
                    </div>
                    
                    <p className="text-sm font-bold text-slate-800 thai-text mb-8 text-center bg-slate-50 p-4 rounded-xl border border-slate-200">
                       ระบบเปลี่ยนไปใช้ <strong>ระบบสำรอง (Cosine Similarity พื้นฐาน)</strong> อัตโนมัติ ผลลัพธ์อาจมีความแม่นยำลดลงเล็กน้อย คุณต้องการดำเนินการตรวจสอบต่อไปหรือไม่?
                    </p>
                    
                    <div className="flex gap-4">
                       <button 
                          type="button"
                          onClick={() => { setFallbackWarning(null); setCurrentStep(1); setInternalPairs([]); }}
                          className={`flex-1 px-6 py-3.5 min-h-[44px] rounded-2xl font-bold text-slate-700 bg-white border-2 border-slate-200 hover:bg-slate-50 hover:border-slate-300 transition-colors thai-text text-sm ${FOCUS_RING}`}
                       >
                          ยกเลิก (รอ AI พร้อม)
                       </button>
                       <button 
                          type="button"
                          onClick={() => setFallbackWarning({ ...fallbackWarning, active: false })}
                          className={`flex-1 px-6 py-3.5 min-h-[44px] rounded-2xl font-bold text-amber-950 bg-amber-400 hover:bg-amber-500 transition-colors thai-text shadow-md text-sm ${FOCUS_RING}`}
                       >
                          ยอมรับและทำต่อ
                       </button>
                    </div>
                 </div>
              </div>
            )}

            {/* NEW Step 3: Scan Preview and Report Table */}
            {currentStep === 3 && !fallbackWarning?.active && internalPairs.length > 0 && (
              <div className="space-y-8 animate-in fade-in slide-in-from-bottom-12 duration-700">
                <div className="flex items-center justify-between">
                   <div>
                      <h3 className="text-2xl font-black text-slate-900 tracking-tight uppercase thai-text">รายงานการสแกนคลังสินค้า (Scanning Report)</h3>
                      <p className="text-indigo-500 text-sm font-black uppercase tracking-[0.2em] mt-1">ผลลัพธ์การคัดกรองคู่สินค้าซ้ำด้วยอัลกอริทึม</p>
                   </div>
                </div>

                {/* Dashboard Stats */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                   <div className="premium-card p-6 bg-white border-slate-100 flex items-center gap-4">
                      <div className="w-12 h-12 rounded-2xl bg-indigo-50 text-indigo-600 flex items-center justify-center">
                         <DatabaseIcon className="w-6 h-6" />
                      </div>
                      <div>
                         <p className="text-sm font-black text-slate-500 uppercase tracking-wider">ตรวจสอบคลังสินค้า</p>
                         <p className="text-2xl font-black text-slate-800 mt-1">{totalScanned.toLocaleString()} รายการ</p>
                      </div>
                   </div>
                   <div className="premium-card p-6 bg-white border-slate-100 flex items-center gap-4">
                      <div className="w-12 h-12 rounded-2xl bg-amber-50 text-amber-600 flex items-center justify-center">
                         <ScaleIcon className="w-6 h-6" />
                      </div>
                      <div>
                         <p className="text-sm font-black text-slate-500 uppercase tracking-wider">เกณฑ์ความเหมือนเวกเตอร์</p>
                         <p className="text-2xl font-black text-slate-800 mt-1">&gt;= {(scanThreshold * 100).toFixed(0)}%</p>
                      </div>
                   </div>
                   <div className="premium-card p-6 bg-white border-slate-100 flex items-center gap-4">
                      <div className="w-12 h-12 rounded-2xl bg-rose-50 text-rose-600 flex items-center justify-center">
                         <AlertCircle className="w-6 h-6 motion-safe:animate-pulse" />
                      </div>
                      <div>
                         <p className="text-sm font-black text-slate-500 uppercase tracking-wider">ตรวจพบคู่ซ้ำแฝงในระบบ</p>
                         <p className="text-2xl font-black text-rose-600 mt-1">{internalPairs.length} คู่</p>
                      </div>
                   </div>
                </div>

                {/* ทุกชั้นของคิว — ไม่มีอะไรหายไปเงียบๆ (ตั๋ว 02) */}
                {scanSummary && (
                   <div className="premium-card p-6 bg-white border-slate-100 space-y-3" role="status">
                      <p className="text-base font-black text-slate-800 thai-text">
                         แสดง {internalPairs.length.toLocaleString()} จาก {scanSummary.pairs_found.toLocaleString()} คู่
                      </p>
                      <ul className="flex flex-wrap gap-x-6 gap-y-1 text-sm text-slate-700 thai-text">
                         <li>ถึงเกณฑ์ {scanSummary.candidates_found.toLocaleString()} คู่</li>
                         <li>คนหรือกฎตัดสินแล้ว {scanSummary.skipped_resolved.toLocaleString()} คู่ (ไม่ต้องดูซ้ำ)</li>
                         <li>ML เดาว่าคนละชิ้น {scanSummary.ml_different_count.toLocaleString()} คู่ (ยังให้คนตรวจ — ติดป้าย ML เท่านั้น ไม่ผลักลงท้ายคิว)</li>
                      </ul>
                      <p className="text-sm font-bold text-indigo-800 thai-text">
                         AI Agent คัดกรองแล้ว: ยืนยันซ้ำ {(scanSummary.agent_duplicate_count ?? 0).toLocaleString()} คู่ • ก้ำกึ่งต้องให้คนดู {(scanSummary.agent_uncertain_count ?? 0).toLocaleString()} คู่ • คนละสินค้า {(scanSummary.agent_different_count ?? 0).toLocaleString()} คู่
                      </p>
                      <div className="flex flex-wrap gap-2 pt-1">
                         {[
                           { key: 'all' as const, label: `แสดงทั้งหมด (${agentCountsInView.all})` },
                           { key: 'actionable' as const, label: `เฉพาะคู่ที่ต้องดู (${agentCountsInView.actionable})` },
                           { key: 'duplicate' as const, label: `AI ยืนยันซ้ำ (${agentCountsInView.duplicate})` },
                           { key: 'uncertain' as const, label: `ก้ำกึ่ง (${agentCountsInView.uncertain})` },
                           { key: 'different' as const, label: `AI ว่าคนละชิ้น (${agentCountsInView.different})` },
                         ].map((tab) => (
                           <button
                             key={tab.key}
                             type="button"
                             onClick={() => setAgentFilter(tab.key)}
                             aria-pressed={agentFilter === tab.key}
                             className={`px-3 py-1.5 min-h-[44px] rounded-xl text-sm font-bold border transition-colors thai-text ${FOCUS_RING} ${
                               agentFilter === tab.key
                                 ? 'bg-indigo-600 text-white border-indigo-600'
                                 : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                             }`}
                           >
                             {tab.label}
                           </button>
                         ))}
                      </div>
                      {scanSummary.pairs_found > internalPairs.length && (
                         <button
                            type="button"
                            onClick={() => scanInternalCatalog(scanSummary.pairs_found)}
                            className={`px-6 py-3 min-h-[44px] rounded-2xl font-bold text-indigo-700 bg-indigo-50 border border-indigo-200 hover:bg-indigo-100 transition-colors thai-text text-sm ${FOCUS_RING}`}
                         >
                            สแกนใหม่ให้ครบ {scanSummary.pairs_found.toLocaleString()} คู่
                         </button>
                      )}
                   </div>
                )}

                {/* Table of Duplicates */}
                <div className="premium-card p-0 overflow-hidden bg-white border-slate-100 shadow-xl">
                   <div className="px-4 sm:px-8 py-5 bg-slate-900 border-b border-slate-800 flex flex-wrap gap-2 justify-between items-center">
                      <span className="text-sm font-black text-white uppercase tracking-wider thai-text">ตารางสรุปคู่ซ้ำจากการตรวจของระบบ (Algorithm Output)</span>
                      <span className="text-sm font-medium text-slate-300 thai-text">ML &amp; AI Agent ติดป้ายเท่านั้น ไม่ซ่อนคู่</span>
                   </div>
                   {/* จอกว้าง: ตาราง 5 คอลัมน์ */}
                   <div className="hidden md:block overflow-x-auto">
                      <table className="w-full text-left border-collapse">
                         <caption className="sr-only">ตารางสรุปคู่ซ้ำจากการตรวจของระบบ</caption>
                         <thead>
                            <tr className="bg-slate-50 border-b border-slate-200">
                               <th scope="col" className="px-8 py-4 text-sm font-bold text-slate-700 uppercase tracking-wider w-[28%]">สินค้าฝั่ง A</th>
                               <th scope="col" className="px-8 py-4 text-sm font-bold text-slate-700 uppercase tracking-wider w-[28%]">สินค้าฝั่ง B</th>
                               <th scope="col" className="px-6 py-4 text-sm font-bold text-slate-700 uppercase tracking-wider text-center w-[10%]">ความคล้ายเวกเตอร์</th>
                               <th scope="col" className="px-6 py-4 text-sm font-bold text-slate-700 uppercase tracking-wider text-center w-[12%]">ML ประเมิน</th>
                               <th scope="col" className="px-6 py-4 text-sm font-bold text-slate-700 uppercase tracking-wider text-left w-[22%]">AI Agent วินิจฉัย</th>
                            </tr>
                         </thead>
                         <tbody className="divide-y divide-slate-100">
                            {filteredPairs.map((pair, idx) => {
                               const mlLabel = mlLabelOf(pair);
                               const agentLabel = agentLabelOf(pair);
                               return (
                                  <tr key={`${pair.id_a}-${pair.id_b}-${idx}`} className="hover:bg-slate-50/80 transition-colors">
                                     <td className="px-8 py-4">
                                        <p className="text-sm font-black text-slate-800 thai-text">{pair.name_a}</p>
                                        <p className="text-sm text-slate-500 font-medium mt-1 uppercase">SKU: {pair.sku_a || 'N/A'} • {pair.category_a}</p>
                                     </td>
                                     <td className="px-8 py-4">
                                        <p className="text-sm font-black text-slate-800 thai-text">{pair.name_b}</p>
                                        <p className="text-sm text-slate-500 font-medium mt-1 uppercase">SKU: {pair.sku_b || 'N/A'} • {pair.category_b}</p>
                                     </td>
                                     <td className="px-6 py-4 text-center">
                                        <span className="text-sm font-black text-slate-700 font-mono">{(pair.similarity * 100).toFixed(1)}%</span>
                                     </td>
                                     <td className="px-6 py-4 text-center">
                                        <div className="flex flex-col items-center gap-1">
                                           <span className={`inline-flex items-center px-3 py-1 rounded-full text-sm font-bold uppercase tracking-wide border ${mlLabel.cls}`}>
                                              <mlLabel.icon className="w-3.5 h-3.5 mr-1 shrink-0" aria-hidden="true" />{mlLabel.text}
                                           </span>
                                           {pair.confidence && (
                                              <span className="text-sm text-slate-600 font-medium">มั่นใจ {(pair.confidence * 100).toFixed(0)}%</span>
                                           )}
                                        </div>
                                     </td>
                                     <td className="px-6 py-4 text-left align-top">
                                        {agentLabel ? (
                                          <div className="space-y-1">
                                            <div className="flex flex-wrap items-center gap-1.5">
                                              <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-sm font-bold border thai-text ${agentLabel.cls}`}>
                                                <agentLabel.icon className="w-3.5 h-3.5 mr-1 shrink-0" aria-hidden="true" />{agentLabel.text}
                                              </span>
                                              {pair.agent_confidence != null && (
                                                <span className="text-sm text-slate-600 font-medium">
                                                  {(pair.agent_confidence * 100).toFixed(0)}%
                                                </span>
                                              )}
                                            </div>
                                            {pair.agent_reason && (
                                              <p className="text-sm text-slate-700 thai-text leading-snug">{pair.agent_reason}</p>
                                            )}
                                          </div>
                                        ) : (
                                          <span className="text-sm text-slate-400 thai-text">ยังไม่ตรวจ</span>
                                        )}
                                     </td>
                                  </tr>
                               );
                            })}
                         </tbody>
                      </table>
                   </div>

                   {/* จอแคบ: การ์ดต่อคู่ ข้อมูลเดียวกับตาราง เรียงลงล่างแทนการเลื่อนแนวนอน */}
                   <ul className="md:hidden divide-y divide-slate-100" aria-label="คู่ซ้ำจากการตรวจของระบบ">
                      {filteredPairs.map((pair, idx) => {
                         const mlLabel = mlLabelOf(pair);
                         const agentLabel = agentLabelOf(pair);
                         return (
                            <li key={`${pair.id_a}-${pair.id_b}-${idx}`} data-testid={`dedup-pair-card-${idx}`} className="p-4 space-y-3 min-w-0">
                               <div className="flex flex-wrap items-center justify-between gap-2">
                                  <span className="text-sm font-bold text-slate-600 thai-text">
                                     ความคล้าย <span className="font-black text-slate-800 font-mono">{(pair.similarity * 100).toFixed(1)}%</span>
                                  </span>
                                  <span className={`inline-flex items-center px-3 py-1 rounded-full text-sm font-bold border thai-text ${mlLabel.cls}`}>
                                     <mlLabel.icon className="w-3.5 h-3.5 mr-1 shrink-0" aria-hidden="true" />{mlLabel.text}
                                     {pair.confidence ? ` · ${(pair.confidence * 100).toFixed(0)}%` : ''}
                                  </span>
                               </div>
                               {([['A', pair.name_a, pair.sku_a, pair.category_a], ['B', pair.name_b, pair.sku_b, pair.category_b]] as const).map(([side, name, sku, category]) => (
                                  <div key={side} className="min-w-0">
                                     <p className="text-sm font-black text-slate-800 thai-text break-words">
                                        <span className="text-slate-400 mr-1.5">{side}</span>{name}
                                     </p>
                                     <p className="text-sm text-slate-500 font-medium mt-0.5 break-all">SKU: {sku || 'N/A'} • {category}</p>
                                  </div>
                               ))}
                               {agentLabel ? (
                                  <div className="space-y-1">
                                     <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-sm font-bold border thai-text ${agentLabel.cls}`}>
                                        <agentLabel.icon className="w-3.5 h-3.5 mr-1 shrink-0" aria-hidden="true" />{agentLabel.text}
                                        {pair.agent_confidence != null ? ` · ${(pair.agent_confidence * 100).toFixed(0)}%` : ''}
                                     </span>
                                     {pair.agent_reason && (
                                        <p className="text-sm text-slate-700 thai-text leading-snug break-words">{pair.agent_reason}</p>
                                     )}
                                  </div>
                               ) : (
                                  <p className="text-sm text-slate-400 thai-text">AI Agent ยังไม่ตรวจ</p>
                               )}
                            </li>
                         );
                      })}
                   </ul>
                </div>

                {/* Navigation Actions */}
                <div className="flex justify-end items-center gap-4">
                   <button 
                      type="button"
                      onClick={() => { setCurrentStep(1); setInternalPairs([]); setAuditList([]); }}
                      className={`px-8 py-4 rounded-2xl font-bold text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 transition-colors thai-text uppercase text-sm tracking-wider ${FOCUS_RING}`}
                   >
                      ยกเลิกและตั้งค่าใหม่
                   </button>
                   <button 
                      type="button"
                      onClick={startAudit}
                      className={`btn-premium px-10 py-4 text-sm group ${FOCUS_RING}`}
                   >
                      <SparklesIcon className="w-4 h-4 mr-2 motion-safe:group-hover:animate-bounce" aria-hidden="true" />
                      <span className="thai-text uppercase tracking-widest font-black">เริ่มกระบวนการสะสางข้อมูลรายคู่ (Proceed to Audit)</span>
                   </button>
                </div>
              </div>
            )}

            {/* Step 4: Database Audit Resolution (Manual comparison and merge) */}
            {currentStep === 4 && !fallbackWarning?.active && auditList[internalCurrentIndex] && (
              <div className="space-y-12 animate-in fade-in slide-in-from-bottom-12 duration-700">
                <div className="flex flex-wrap items-center justify-between gap-3">
                   <div>
                      <h3 className="text-2xl font-black text-slate-900 tracking-tight uppercase">Audit Database Duplicates</h3>
                      <p className="text-indigo-600 text-sm font-bold uppercase tracking-wider mt-1">คลังข้อมูลสินค้าซ้ำในฐานข้อมูลหลัก</p>
                   </div>
                   <div className="px-6 py-2 bg-indigo-500 rounded-2xl text-white font-black text-sm shadow-lg shadow-indigo-100 tracking-tighter italic whitespace-nowrap">
                      {internalCurrentIndex + 1} / {auditList.length} คู่
                   </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 relative">
                   <div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 z-20 hidden lg:flex w-20 h-20 rounded-full bg-white shadow-2xl border border-slate-50 items-center justify-center">
                      <ScaleIcon className="w-8 h-8 text-indigo-500 motion-safe:animate-pulse" aria-hidden="true" />
                   </div>

                   {[
                     { 
                       type: 'สินค้าฝั่ง A (ซ้าย)', 
                       name_th: auditList[internalCurrentIndex].name_a, 
                       sku: auditList[internalCurrentIndex].sku_a,
                       category: auditList[internalCurrentIndex].category_a,
                       price: auditList[internalCurrentIndex].price_a,
                       cost: auditList[internalCurrentIndex].cost_a,
                       barcode: auditList[internalCurrentIndex].barcode_a,
                       warnings: auditList[internalCurrentIndex].warnings_a,
                       color: 'indigo', 
                       side: 'a' as const
                     },
                     { 
                       type: 'สินค้าฝั่ง B (ขวา)', 
                       name_th: auditList[internalCurrentIndex].name_b, 
                       sku: auditList[internalCurrentIndex].sku_b,
                       category: auditList[internalCurrentIndex].category_b,
                       price: auditList[internalCurrentIndex].price_b,
                       cost: auditList[internalCurrentIndex].cost_b,
                       barcode: auditList[internalCurrentIndex].barcode_b,
                       warnings: auditList[internalCurrentIndex].warnings_b,
                       color: 'emerald', 
                       side: 'b' as const
                     }
                   ].map((item, i) => (
                     <div key={i} className={`premium-card p-0 overflow-hidden bg-white border-slate-100 hover:border-indigo-50 hover:shadow-xl transition-all duration-300`}>
                        <div className={`px-6 py-3 bg-${i === 0 ? 'indigo-600' : 'emerald-600'} text-white flex justify-between items-center`}>
                           <span className="text-sm font-black uppercase tracking-[0.2em]">{item.type}</span>
                           <span className="text-sm font-black bg-white/20 px-3 py-1 rounded-lg">SKU: {item.sku}</span>
                        </div>
                        <div className="p-8 flex flex-col justify-between min-h-[240px] gap-4">
                           <p className="text-xl font-black text-slate-800 thai-text leading-relaxed tracking-tight">
                              {item.name_th}
                           </p>
                           <div className="grid grid-cols-3 gap-2 rounded-xl bg-slate-50 border border-slate-100 p-3 text-sm">
                              <div>
                                 <span className="block text-slate-500 font-bold">ราคาขาย</span>
                                 <span className="font-black text-slate-900">{formatMoney(item.price)}</span>
                              </div>
                              <div>
                                 <span className="block text-slate-500 font-bold">ต้นทุน</span>
                                 <span className="font-black text-slate-900">{formatMoney(item.cost)}</span>
                              </div>
                              <div>
                                 <span className="block text-slate-500 font-bold">บาร์โค้ด</span>
                                 <span className="font-mono font-bold text-slate-800 break-all">{item.barcode || '—'}</span>
                              </div>
                           </div>
                           {item.warnings && item.warnings.length > 0 && (
                             <div className="flex flex-wrap gap-1.5">
                               {item.warnings.map((w) => (
                                 <span key={w} className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-amber-50 border border-amber-200 text-amber-800 text-sm font-bold">
                                   <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                                   {formatWarningLabel(w)}
                                 </span>
                               ))}
                             </div>
                           )}
                           <div className="pt-3 border-t border-slate-100 flex items-center justify-between">
                              <span className="flex items-center gap-1.5 text-sm font-bold text-slate-500 uppercase tracking-wider">
                                 <Tag className="w-3.5 h-3.5 text-slate-500" aria-hidden="true" />
                                 {item.category}
                              </span>
                           </div>
                        </div>
                     </div>
                   ))}
                </div>

                {/* Symmetric Control Center below the cards */}
                <div className="bg-slate-950 p-10 rounded-[48px] text-center shadow-2xl relative overflow-hidden">
                   <div className="flex flex-col items-center gap-4 mb-8">
                      <div className="inline-flex gap-2 items-center bg-white/5 border border-white/10 px-6 py-2 rounded-full">
                         <span className="text-sm font-bold text-indigo-400 uppercase tracking-wider">Semantic Match:</span>
                         <span className="text-sm font-black text-white italic tracking-wider">{(auditList[internalCurrentIndex].similarity * 100).toFixed(1)}% Match</span>
                      </div>

                      {auditList[internalCurrentIndex].reason && (
                         <div className="max-w-xl w-full bg-white/5 border border-white/10 rounded-2xl p-4 text-left">
                            <div className="flex items-center gap-2 mb-1">
                               <span className={`w-2 h-2 rounded-full ${auditList[internalCurrentIndex].ml_prediction === 'similar' ? 'bg-rose-500 motion-safe:animate-ping' : 'bg-amber-500 motion-safe:animate-pulse'}`} aria-hidden="true" />
                               <span className="text-sm font-medium text-slate-300 uppercase tracking-wider">ผลการประเมินวิเคราะห์โดยระบบ (AI Reason)</span>
                            </div>
                            <p className="text-sm font-bold text-slate-200 thai-text leading-relaxed">
                               {auditList[internalCurrentIndex].reason}
                            </p>
                         </div>
                      )}

                      {(auditList[internalCurrentIndex].agent_verdict || auditList[internalCurrentIndex].agent_reason) && (
                         <div className="max-w-xl w-full bg-indigo-950/60 border border-indigo-400/30 rounded-2xl p-4 text-left space-y-1">
                            <div className="flex flex-wrap items-center gap-2">
                               <span className="text-sm font-bold text-indigo-300 thai-text">AI Agent วินิจฉัย:</span>
                               {(() => {
                                 const label = agentLabelOf(auditList[internalCurrentIndex]) ?? { icon: HelpCircleIcon, text: 'ก้ำกึ่ง' }
                                 return (
                                   <span className="inline-flex items-center text-sm font-black text-white thai-text">
                                     <label.icon className="w-4 h-4 mr-1 shrink-0" aria-hidden="true" />{label.text}
                                   </span>
                                 )
                               })()}
                               {auditList[internalCurrentIndex].agent_confidence != null && (
                                 <span className="text-sm text-indigo-200 font-medium">
                                   (มั่นใจ {(auditList[internalCurrentIndex].agent_confidence! * 100).toFixed(0)}%)
                                 </span>
                               )}
                            </div>
                            {auditList[internalCurrentIndex].agent_reason && (
                               <p className="text-sm font-medium text-slate-200 thai-text leading-relaxed">
                                  {auditList[internalCurrentIndex].agent_reason}
                               </p>
                            )}
                         </div>
                      )}
                   </div>

                   <h4 className="text-lg font-black text-white thai-text mb-2 uppercase tracking-tight">การตัดสินใจสะสางข้อมูลซ้ำซ้อน</h4>
                   <p className="text-sm text-slate-300 font-medium uppercase tracking-wider mb-8">
                     สามารถใช้ปุ่มลัดคีย์บอร์ด [A] [S] [D] หรือปุ่มลูกศร [←] [↓] [→] เพื่อทำงานได้รวดเร็วยิ่งขึ้น
                   </p>

                   {getMergeConflictReasons(auditList[internalCurrentIndex]).length > 0 && (
                     <div
                       role="alert"
                       data-testid="merge-conflict-banner"
                       className="mb-6 rounded-2xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900 flex items-start gap-3 text-left max-w-2xl mx-auto"
                     >
                       <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" aria-hidden="true" />
                       <div className="space-y-1">
                         <p className="font-black">ข้อมูลราคาหรือบาร์โค้ดไม่ตรงกัน — ควรตรวจสอบก่อนกดยุบรวม</p>
                         <p className="font-semibold text-amber-800">
                           {getMergeConflictReasons(auditList[internalCurrentIndex]).join(' · ')}
                         </p>
                       </div>
                     </div>
                   )}

                   <div className="flex flex-col md:flex-row justify-center items-center gap-6">
                      {/* Merge A (Keep Left) */}
                      <button 
                         type="button"
                         disabled={loading}
                         aria-label="ยุบรวมโดยเก็บฝั่งซ้าย สินค้า A"
                         onClick={() => requestMerge('a')}
                         className={`w-full md:w-auto bg-indigo-600 hover:bg-indigo-700 text-white shadow-lg shadow-indigo-500/10 px-8 py-4 rounded-[20px] font-black text-sm transition-all hover:scale-105 flex items-center justify-center gap-3 ${FOCUS_RING}`}
                      >
                         <div className="flex items-center gap-1 bg-white/15 px-2 py-0.5 rounded text-sm font-mono border border-white/20 select-none">
                            <span>A</span>
                            <span>/</span>
                            <span>←</span>
                         </div>
                         <span className="thai-text uppercase font-black tracking-wide"><ArrowLeftIcon className="inline w-4 h-4 mr-1 -mt-0.5" aria-hidden="true" />ยุบรวม: เก็บฝั่งซ้าย (A)</span>
                      </button>

                      {/* Keep Both / Different */}
                      <button 
                         type="button"
                         disabled={loading}
                         aria-label="ระบุว่าเป็นคนละสินค้า เก็บทั้งสองรายการ"
                         onClick={() => resolveInternalPair('keep_both')}
                         className={`w-full md:w-auto bg-slate-800 hover:bg-slate-700 text-white border border-slate-700 px-8 py-4 rounded-[20px] font-black text-sm transition-all hover:scale-105 flex items-center justify-center gap-3 ${FOCUS_RING}`}
                      >
                         <div className="flex items-center gap-1 bg-white/15 px-2 py-0.5 rounded text-sm font-mono border border-white/20 select-none">
                            <span>S</span>
                            <span>/</span>
                            <span>↓</span>
                         </div>
                         <span className="thai-text uppercase font-black tracking-wide"><ShieldCheckIcon className="inline w-4 h-4 mr-1 -mt-0.5" aria-hidden="true" />เป็นคนละสินค้า (Keep Both)</span>
                      </button>

                      {/* Merge B (Keep Right) */}
                      <button 
                         type="button"
                         disabled={loading}
                         aria-label="ยุบรวมโดยเก็บฝั่งขวา สินค้า B"
                         onClick={() => requestMerge('b')}
                         className={`w-full md:w-auto bg-emerald-600 hover:bg-emerald-700 text-white shadow-lg shadow-emerald-500/10 px-8 py-4 rounded-[20px] font-black text-sm transition-all hover:scale-105 flex items-center justify-center gap-3 ${FOCUS_RING}`}
                      >
                         <div className="flex items-center gap-1 bg-white/15 px-2 py-0.5 rounded text-sm font-mono border border-white/20 select-none">
                            <span>D</span>
                            <span>/</span>
                            <span>→</span>
                         </div>
                         <span className="thai-text uppercase font-black tracking-wide"><ArrowRightIcon className="inline w-4 h-4 mr-1 -mt-0.5" aria-hidden="true" />ยุบรวม: เก็บฝั่งขวา (B)</span>
                      </button>
                   </div>
                </div>
              </div>
            )}

            {auditList[internalCurrentIndex] && (
              <Modal
                isOpen={pendingMergeSide !== null}
                onClose={() => setPendingMergeSide(null)}
                title="ยืนยันการยุบรวมสินค้าที่มีข้อมูลต่างกัน"
                titleId="merge-confirm-title"
                dataTestId="merge-confirm-modal"
                maxWidth="max-w-lg"
              >
                <div className="space-y-4 text-sm text-slate-700">
                  <div className="flex items-start gap-3 rounded-xl bg-amber-50 border border-amber-200 p-3 text-amber-900">
                    <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" aria-hidden="true" />
                    <div className="space-y-1 text-sm">
                      <p className="font-bold">พบความแตกต่างระหว่างสินค้า A และ B:</p>
                      <ul className="list-disc pl-4 space-y-0.5">
                        {getMergeConflictReasons(auditList[internalCurrentIndex]).map((reason) => (
                          <li key={reason}>{reason}</li>
                        ))}
                      </ul>
                      <p className="text-amber-800 pt-1">
                        หากยืนยันยุบรวม ระบบจะเก็บบาร์โค้ดฝั่งที่ถูกยุบเป็นบาร์โค้ดสำรองให้ตัวหลักโดยอัตโนมัติ
                      </p>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-sm">
                    <div className="rounded-xl border border-indigo-100 bg-indigo-50/40 p-3 space-y-1">
                      <p className="font-black text-indigo-700">ฝั่ง A {pendingMergeSide === 'a' ? '(จะเก็บไว้)' : '(จะยุบทิ้ง)'}</p>
                      <p className="font-bold text-slate-900">{auditList[internalCurrentIndex].name_a}</p>
                      <p>ราคา: {formatMoney(auditList[internalCurrentIndex].price_a)} · ทุน: {formatMoney(auditList[internalCurrentIndex].cost_a)}</p>
                      <p className="font-mono">บาร์โค้ด: {auditList[internalCurrentIndex].barcode_a || '—'}</p>
                    </div>
                    <div className="rounded-xl border border-emerald-100 bg-emerald-50/40 p-3 space-y-1">
                      <p className="font-black text-emerald-700">ฝั่ง B {pendingMergeSide === 'b' ? '(จะเก็บไว้)' : '(จะยุบทิ้ง)'}</p>
                      <p className="font-bold text-slate-900">{auditList[internalCurrentIndex].name_b}</p>
                      <p>ราคา: {formatMoney(auditList[internalCurrentIndex].price_b)} · ทุน: {formatMoney(auditList[internalCurrentIndex].cost_b)}</p>
                      <p className="font-mono">บาร์โค้ด: {auditList[internalCurrentIndex].barcode_b || '—'}</p>
                    </div>
                  </div>
                  <div className="flex justify-end gap-3 pt-2">
                    <button
                      type="button"
                      onClick={() => setPendingMergeSide(null)}
                      className={`px-4 py-2 min-h-[44px] rounded-xl border border-slate-200 bg-white text-slate-700 font-bold text-sm hover:bg-slate-50 ${FOCUS_RING}`}
                    >
                      ยกเลิก
                    </button>
                    <button
                      type="button"
                      data-testid="confirm-merge-anyway"
                      disabled={loading}
                      onClick={() => {
                        const side = pendingMergeSide
                        setPendingMergeSide(null)
                        if (side) void resolveInternalPair('merge', side)
                      }}
                      className={`px-4 py-2 min-h-[44px] rounded-xl bg-amber-600 text-white font-bold text-sm hover:bg-amber-700 ${FOCUS_RING}`}
                    >
                      ยืนยันยุบรวม
                    </button>
                  </div>
                </div>
              </Modal>
            )}

             {/* Step 5: Audit Complete Summary */}
             {currentStep === 5 && (
               <div className="premium-card p-16 bg-white border-slate-200 text-center flex flex-col items-center justify-center animate-in fade-in zoom-in duration-500">
                  <div className="w-20 h-20 rounded-full bg-emerald-100 border-4 border-emerald-500 flex items-center justify-center mb-8 shadow-xl shadow-emerald-100">
                     <CheckIcon className="w-10 h-10 text-emerald-600" aria-hidden="true" />
                  </div>

                  <h3 className="text-3xl font-black text-slate-900 mb-2 uppercase tracking-tight thai-text">เสร็จสิ้นภารกิจตรวจสอบคุณภาพ!</h3>
                  <p className="text-sm font-bold text-slate-600 uppercase tracking-wider mb-10 leading-relaxed max-w-md">
                     คุณได้ทำการสะสางความซ้ำซ้อนของข้อมูลคลังสอนระบบ baseline ปัจจุบันเรียบร้อยแล้ว
                  </p>

                  <div className="grid grid-cols-2 gap-8 w-full max-w-md mb-12 p-6 bg-white rounded-3xl border border-slate-200 shadow-sm">
                     <div className="text-center">
                        <p className="text-sm font-black text-indigo-600">{resolvedCount.merged} รายการ</p>
                        <p className="text-sm font-bold text-slate-600 uppercase tracking-wider mt-1">สินค้าที่กดยุบรวม (Merged)</p>
                     </div>
                     <div className="text-center">
                        <p className="text-sm font-black text-emerald-600">{resolvedCount.kept} คู่</p>
                        <p className="text-sm font-bold text-slate-600 uppercase tracking-wider mt-1">คู่อลุ่มอล่วย (Kept Both)</p>
                     </div>
                  </div>

                  <button 
                     type="button"
                     onClick={() => { setCurrentStep(1); setInternalPairs([]); }}
                     className={`btn-premium px-16 py-6 group h-auto ${FOCUS_RING}`}
                  >
                     <RefreshCcwIcon className="w-5 h-5 mr-3 motion-safe:group-hover:rotate-180 transition-transform duration-700" aria-hidden="true" />
                     <span className="thai-text uppercase tracking-widest font-black">สแกนตรวจสอบใหม่อีกครั้ง</span>
                  </button>
               </div>
             )}
          </div>
        </div>
      </div>
    </div>
  )
}
