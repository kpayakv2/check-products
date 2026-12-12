'use client'

import { useState, useEffect, useCallback } from 'react'
import { 
  CheckCircle, 
  XCircle, 
  Search, 
  Tag, 
  Layers, 
  AlertCircle,
  ArrowRight,
  Filter,
  RefreshCcw,
  Save,
  Trash2
} from 'lucide-react'
import { motion, AnimatePresence } from 'framer-motion'
import { toast } from 'react-hot-toast'
import { supabase } from '@/utils/supabase'
import { FOCUS_RING } from '@/components/ui/Modal'
import type { Product } from '@/types'

const PAGE_SIZE = 20

type InlineEdit = {
  price?: string
  unit_name?: string
  barcode?: string
  category_id?: string
}

function formatMoney(v?: number | null): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${v.toLocaleString('th-TH', { minimumFractionDigits: 0, maximumFractionDigits: 2 })} ฿`
}

export default function VerifyTab() {
  const [activeTab, setActiveTab] = useState<'dedup' | 'category' | 'approved'>('dedup')
  const [products, setProducts] = useState<Product[]>([])
  const [loading, setLoading] = useState(true)
  const [taxonomy, setTaxonomy] = useState<any[]>([])
  const [stats, setStats] = useState({ dedup: 0, category: 0, approved: 0 })
  const [busyId, setBusyId] = useState<string | null>(null)
  const [page, setPage] = useState(0)
  const [edits, setEdits] = useState<Record<string, InlineEdit>>({})
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [batchBusy, setBatchBusy] = useState(false)

  const switchTab = useCallback((tab: 'dedup' | 'category' | 'approved') => {
    setActiveTab(tab)
    setPage(0)
    setSelectedIds([])
  }, [])

  const fetchData = useCallback(async () => {
    setLoading(true)
    try {
      // 1. Fetch Stats
      const { count: dedupCount } = await supabase
        .from('products')
        .select('*', { count: 'exact', head: true })
        .eq('status', 'pending_review_dedup')
      
      const { count: catCount } = await supabase
        .from('products')
        .select('*', { count: 'exact', head: true })
        .eq('status', 'pending_review_category')

      const { count: approvedCount } = await supabase
        .from('products')
        .select('*', { count: 'exact', head: true })
        .eq('status', 'approved')
      
      setStats({ 
        dedup: dedupCount || 0, 
        category: catCount || 0,
        approved: approvedCount || 0
      })

      // 2. Fetch Active Tab Products
      const statusMap = {
        'dedup': 'pending_review_dedup',
        'category': 'pending_review_category',
        'approved': 'approved'
      }
      
      const from = page * PAGE_SIZE
      const to = from + PAGE_SIZE - 1

      const { data } = await supabase
        .from('products')
        .select('*')
        .eq('status', statusMap[activeTab])
        .order('created_at', { ascending: false })
        .range(from, to)
      
      setProducts(data || [])
    } catch (err) {
      console.error('Error fetching data:', err)
    } finally {
      setLoading(false)
    }
  }, [activeTab, page])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  // แยกออกมาเป็น effect ของตัวเอง — เดิมอยู่ใน fetchData ที่มี taxonomy.length เป็น dependency
  // พอโหลดหมวดหมู่เสร็จ dependency ก็เปลี่ยน ทำให้โหลดรายการใหม่ทั้งชุดซ้ำอีกรอบทุกครั้งที่เข้าหน้า
  useEffect(() => {
    supabase
      .from('taxonomy_nodes')
      .select('id, name_th')
      .then(({ data }) => setTaxonomy(data || []))
  }, [])

  const updateEdit = (id: string, field: keyof InlineEdit, value: string) => {
    setEdits(prev => ({
      ...prev,
      [id]: { ...(prev[id] || {}), [field]: value },
    }))
  }

  const buildEditFields = (id: string): {
    price?: number | null
    unit_name?: string | null
    barcode?: string | null
  } => {
    const edit = edits[id]
    if (!edit) return {}
    const out: { price?: number | null; unit_name?: string | null; barcode?: string | null } = {}
    if (edit.price !== undefined) {
      const trimmed = edit.price.trim()
      if (trimmed === '') {
        out.price = null
      } else {
        const num = Number(trimmed)
        if (Number.isNaN(num) || num < 0) {
          throw new Error('ราคาขายต้องเป็นตัวเลขที่ไม่ติดลบ')
        }
        out.price = num
      }
    }
    if (edit.unit_name !== undefined) {
      out.unit_name = edit.unit_name.trim() || null
    }
    if (edit.barcode !== undefined) {
      out.barcode = edit.barcode.trim() || null
    }
    return out
  }

  /**
   * ทุกคำตัดสินต้องผ่าน /api/verify ที่ใช้ service role
   * เขียนตรงด้วย anon key ไม่ได้ — RLS กรองแถวทิ้งก่อน แล้วคืน 200 พร้อมของว่าง
   * หน้าเว็บจึงเคยขึ้นว่าเรียบร้อยทั้งที่ไม่มีอะไรถูกบันทึกเลย
   */
  const submitDecision = async (
    id: string,
    action: 'keep' | 'discard' | 'confirm_category',
    categoryId?: string
  ) => {
    let extraFields: { price?: number | null; unit_name?: string | null; barcode?: string | null } = {}
    if (action === 'confirm_category') {
      try {
        extraFields = buildEditFields(id)
      } catch (err) {
        toast.error(err instanceof Error ? err.message : 'ข้อมูลที่แก้ไขไม่ถูกต้อง')
        return
      }
    }

    setBusyId(id)
    try {
      const response = await fetch('/api/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ product_id: id, action, category_id: categoryId, ...extraFields }),
      })
      const payload = await response.json()
      if (!response.ok || !payload.success) {
        throw new Error(payload.error || 'บันทึกไม่สำเร็จ')
      }

      // เอารายการที่ตัดสินแล้วออกเมื่อ route ยืนยันว่าบันทึกจริง ไม่ใช่ตัดออกไปก่อน
      setProducts(current => current.filter(p => p.id !== id))
      setSelectedIds(current => current.filter(item => item !== id))
      setStats(current => ({
        ...current,
        [activeTab]: Math.max(current[activeTab] - 1, 0),
        approved: action === 'confirm_category' ? current.approved + 1 : current.approved,
      }))
      toast.success('บันทึกเรียบร้อย')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'บันทึกไม่สำเร็จ')
    } finally {
      setBusyId(null)
    }
  }

  const handleDedupDecision = (id: string, decision: 'keep' | 'discard') =>
    submitDecision(id, decision)

  const handleCategoryConfirm = (id: string, categoryId: string) => {
    if (!categoryId) {
      toast.error('กรุณาเลือกหมวดหมู่ก่อนยืนยัน')
      return
    }
    return submitDecision(id, 'confirm_category', categoryId)
  }

  const handleToggleSelect = (id: string) => {
    setSelectedIds(prev => (prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]))
  }

  const handleToggleSelectAll = () => {
    if (products.length === 0) return
    if (selectedIds.length === products.length) {
      setSelectedIds([])
    } else {
      setSelectedIds(products.map(p => p.id))
    }
  }

  const handleBatchConfirm = async () => {
    const selectedProducts = products.filter(p => selectedIds.includes(p.id))
    if (selectedProducts.length === 0) return

    let items: Array<{
      product_id: string
      category_id: string
      price?: number | null
      unit_name?: string | null
      barcode?: string | null
    }>
    try {
      items = selectedProducts.map((p) => {
        const resolvedCat = edits[p.id]?.category_id ?? p.category_id ?? ''
        if (!resolvedCat) {
          throw new Error(`กรุณาเลือกหมวดหมู่ให้ "${p.name_th}" ก่อนอนุมัติแบบกลุ่ม`)
        }
        return {
          product_id: p.id,
          category_id: resolvedCat,
          ...buildEditFields(p.id),
        }
      })
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'ข้อมูลไม่ครบถ้วน')
      return
    }

    setBatchBusy(true)
    try {
      const response = await fetch('/api/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'batch_confirm_category', items }),
      })
      const payload = await response.json()
      if (!response.ok || !payload.success) {
        throw new Error(payload.error || 'อนุมัติแบบกลุ่มไม่สำเร็จ')
      }

      const doneSet = new Set(items.map(i => i.product_id))
      setProducts(current => current.filter(p => !doneSet.has(p.id)))
      setSelectedIds([])
      setStats(current => ({
        ...current,
        [activeTab]: Math.max(current[activeTab] - items.length, 0),
        approved: current.approved + items.length,
      }))
      toast.success(`อนุมัติสำเร็จ ${items.length} รายการ`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'อนุมัติแบบกลุ่มไม่สำเร็จ')
    } finally {
      setBatchBusy(false)
    }
  }

  const totalPages = Math.max(1, Math.ceil(stats[activeTab] / PAGE_SIZE))

  const renderEvidenceBadges = (p: Product) => (
    <div className="flex flex-wrap items-center gap-2 mt-2 text-sm text-slate-600">
      <span className="px-2.5 py-1 rounded-lg bg-slate-100 font-bold">
        ราคาขาย: {formatMoney(p.price)}
      </span>
      <span className="px-2.5 py-1 rounded-lg bg-slate-100 font-bold">
        ต้นทุน: {formatMoney(p.cost)}
      </span>
      <span className="px-2.5 py-1 rounded-lg bg-slate-100 font-mono">
        บาร์โค้ด: {p.barcode || '—'}
      </span>
      {p.unit_name && (
        <span className="px-2.5 py-1 rounded-lg bg-slate-100 font-medium">
          หน่วย: {p.unit_name}
        </span>
      )}
      {p.sku && (
        <span className="px-2.5 py-1 rounded-lg bg-slate-100 font-mono">
          SKU: {p.sku}
        </span>
      )}
    </div>
  )

  return (
    <div className="h-full bg-[#F8FAFC]">
      <div className="flex-1 flex flex-col overflow-hidden">
        {/* เป็น div ไม่ใช่ main: แท็บนี้อยู่ใน <main> ของหน้าศูนย์ตรวจสอบข้อมูลอยู่แล้ว */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-6 lg:p-8">
          <div className="max-w-6xl mx-auto">
            <div className="flex justify-end mb-4 lg:mb-8">
              <button 
                type="button"
                aria-label="รีเฟรชข้อมูล"
                onClick={fetchData}
                className={`h-11 w-11 flex items-center justify-center bg-white rounded-2xl border border-slate-200 shadow-sm hover:bg-slate-50 transition-colors ${FOCUS_RING}`}
              >
                <RefreshCcw className={`w-5 h-5 text-slate-600 ${loading ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
              </button>
            </div>

            {/* Main Tabs */}
            <div 
              role="tablist"
              aria-label="ด่านการตรวจสอบข้อมูล"
              className="flex flex-wrap gap-1.5 sm:gap-3 mb-6 lg:mb-8 p-1.5 bg-slate-200/60 rounded-[24px] w-fit max-w-full"
            >
              <button 
                id="verify-tab-dedup"
                role="tab"
                type="button"
                aria-selected={activeTab === 'dedup'}
                aria-controls="verify-panel-dedup"
                tabIndex={activeTab === 'dedup' ? 0 : -1}
                onClick={() => switchTab('dedup')}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowRight') {
                    e.preventDefault()
                    switchTab('category')
                    document.getElementById('verify-tab-category')?.focus()
                  }
                }}
                className={`px-8 py-3 min-h-[44px] rounded-[20px] text-sm font-bold transition-all flex items-center gap-2 ${FOCUS_RING} ${
                  activeTab === 'dedup' ? 'bg-white text-indigo-700 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Layers className="w-4 h-4" aria-hidden="true" />
                ด่าน 1: ตรวจของซ้ำ ({stats.dedup})
              </button>
              <button
                id="verify-tab-category"
                role="tab"
                type="button"
                aria-selected={activeTab === 'category'}
                aria-controls="verify-panel-category"
                tabIndex={activeTab === 'category' ? 0 : -1}
                onClick={() => switchTab('category')}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowRight') {
                    e.preventDefault()
                    switchTab('approved')
                    document.getElementById('verify-tab-approved')?.focus()
                  } else if (e.key === 'ArrowLeft') {
                    e.preventDefault()
                    switchTab('dedup')
                    document.getElementById('verify-tab-dedup')?.focus()
                  }
                }}
                data-testid="tab-verify-category"
                className={`px-8 py-3 min-h-[44px] rounded-[20px] text-sm font-bold transition-all flex items-center gap-2 ${FOCUS_RING} ${
                  activeTab === 'category' ? 'bg-white text-amber-800 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Tag className="w-4 h-4" aria-hidden="true" />
                ด่าน 2: ตรวจหมวดหมู่ ({stats.category})
              </button>
              <button 
                id="verify-tab-approved"
                role="tab"
                type="button"
                aria-selected={activeTab === 'approved'}
                aria-controls="verify-panel-approved"
                tabIndex={activeTab === 'approved' ? 0 : -1}
                onClick={() => switchTab('approved')}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft') {
                    e.preventDefault()
                    switchTab('category')
                    document.getElementById('verify-tab-category')?.focus()
                  }
                }}
                className={`px-8 py-3 min-h-[44px] rounded-[20px] text-sm font-bold transition-all flex items-center gap-2 ${FOCUS_RING} ${
                  activeTab === 'approved' ? 'bg-white text-emerald-800 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <CheckCircle className="w-4 h-4" aria-hidden="true" />
                ผ่านฉลุย ({stats.approved})
              </button>
            </div>

            {loading ? (
              <div className="h-64 flex items-center justify-center">
                <RefreshCcw className="w-10 h-10 text-indigo-400 motion-safe:animate-spin" aria-hidden="true" />
              </div>
            ) : (
              <div 
                role="tabpanel"
                id={`verify-panel-${activeTab}`}
                aria-labelledby={`verify-tab-${activeTab}`}
                aria-live="polite"
                tabIndex={0}
                className="space-y-6 focus:outline-none"
              >
                {products.length === 0 ? (
                  <div className="bg-white rounded-[40px] p-20 text-center border-2 border-dashed border-slate-200">
                    <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto mb-6">
                      <CheckCircle className="w-10 h-10 text-slate-300" aria-hidden="true" />
                    </div>
                    <h3 className="text-xl font-bold text-slate-600">ไม่มีรายการค้างตรวจสอบในด่านนี้</h3>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 gap-6">
                    {activeTab === 'dedup' ? (
                      products.map((p) => (
                        <div key={p.id} className="bg-white rounded-[32px] p-8 shadow-sm border border-slate-200 hover:border-indigo-300 transition-all group">
                          <div className="flex items-start justify-between">
                            <div className="flex-1">
                              <div className="flex items-center gap-2 mb-4">
                                <span className="px-3 py-1 bg-amber-100 text-amber-900 border border-amber-300 text-sm font-bold rounded-lg thai-text">อาจซ้ำกับของในสตอก</span>
                                <span className="text-slate-400 text-sm" aria-hidden="true">•</span>
                                <span className="text-slate-600 text-sm font-bold thai-text">ความเหมือน {(p.metadata?.similarity_score * 100).toFixed(1)}%</span>
                              </div>
                              <div className="grid grid-cols-1 md:grid-cols-2 gap-8 items-center">
                                <div>
                                  <p className="text-sm font-bold text-slate-500 uppercase tracking-wider mb-2">ของใหม่ที่พบ</p>
                                  <p className="text-xl font-black text-slate-900 leading-relaxed thai-text break-words">{p.name_th}</p>
                                  <p className="text-sm text-slate-500 mt-2 font-medium break-words">หลังทำความสะอาด: {p.metadata?.clean_name}</p>
                                  {renderEvidenceBadges(p)}
                                </div>
                                <div className="bg-slate-50 p-6 rounded-2xl border border-slate-200">
                                  <p className="text-sm font-bold text-slate-500 uppercase tracking-wider mb-2">คล้ายกับของเดิมชื่อ</p>
                                  <p className="text-lg font-bold text-slate-700 thai-text break-words">{p.metadata?.duplicate_of}</p>
                                </div>
                              </div>
                            </div>
                            <div className="flex flex-col gap-3 ml-8">
                              <button
                                type="button"
                                onClick={() => handleDedupDecision(p.id, 'discard')}
                                disabled={busyId === p.id}
                                data-testid="discard-btn"
                                aria-label={`ซ้ำจริง ลบทิ้ง ${p.name_th}`}
                                className={`p-4 bg-rose-50 text-rose-700 rounded-2xl hover:bg-rose-600 hover:text-white transition-all shadow-sm disabled:opacity-40 ${FOCUS_RING}`}
                                title="ซ้ำจริง - ลบทิ้ง"
                              >
                                <Trash2 className="w-6 h-6" aria-hidden="true" />
                              </button>
                              <button
                                type="button"
                                onClick={() => handleDedupDecision(p.id, 'keep')}
                                disabled={busyId === p.id}
                                data-testid="keep-btn"
                                aria-label={`ไม่ซ้ำ ไปด่านต่อไป ${p.name_th}`}
                                className={`p-4 bg-emerald-50 text-emerald-700 rounded-2xl hover:bg-emerald-600 hover:text-white transition-all shadow-sm disabled:opacity-40 ${FOCUS_RING}`}
                                title="ไม่ซ้ำ - ไปด่านต่อไป"
                              >
                                <CheckCircle className="w-6 h-6" aria-hidden="true" />
                              </button>
                            </div>
                          </div>
                        </div>
                      ))
                    ) : (
                      <>
                        {activeTab === 'category' && (
                          <div className="flex flex-wrap items-center justify-between gap-3 bg-white rounded-2xl px-6 py-4 border border-slate-200 shadow-sm">
                            <label className="flex items-center gap-3 min-h-[44px] text-sm font-bold text-slate-700 cursor-pointer">
                              <input
                                type="checkbox"
                                data-testid="select-all-verify"
                                checked={products.length > 0 && selectedIds.length === products.length}
                                onChange={handleToggleSelectAll}
                                className="w-5 h-5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                              />
                              <span>เลือกทั้งหมดหน้านี้ ({selectedIds.length}/{products.length})</span>
                            </label>
                            <button
                              type="button"
                              data-testid="batch-approve-btn"
                              disabled={selectedIds.length === 0 || batchBusy}
                              onClick={handleBatchConfirm}
                              className={`px-5 py-2.5 min-h-[44px] rounded-xl bg-emerald-600 text-white text-sm font-bold shadow-sm hover:bg-emerald-700 disabled:opacity-40 flex items-center gap-2 ${FOCUS_RING}`}
                            >
                              <Save className="w-4 h-4" aria-hidden="true" />
                              อนุมัติที่เลือก ({selectedIds.length})
                            </button>
                          </div>
                        )}
                        {products.map((p) => (
                        <div key={p.id} className="bg-white rounded-[32px] p-8 shadow-sm border border-slate-200 hover:border-emerald-300 transition-all group">
                          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
                            <div className="flex-1">
                              <div className="flex items-center gap-3 mb-4">
                                {activeTab === 'category' && (
                                  // label ห่อไว้ให้พื้นที่แตะ 44px ทั้งที่ช่องติ๊กเองเห็นแค่ 20px
                                  <label className="-m-3 p-3 flex shrink-0 cursor-pointer">
                                    <input
                                      type="checkbox"
                                      data-testid={`select-product-${p.id}`}
                                      aria-label={`เลือก ${p.name_th}`}
                                      checked={selectedIds.includes(p.id)}
                                      onChange={() => handleToggleSelect(p.id)}
                                      className="w-5 h-5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                                    />
                                  </label>
                                )}
                                <span className="px-3 py-1 bg-indigo-100 text-indigo-900 border border-indigo-300 text-sm font-bold rounded-lg thai-text">สินค้าใหม่ ไม่ซ้ำสตอก</span>
                                <span className="text-slate-400 text-sm" aria-hidden="true">•</span>
                                <span className="text-slate-600 text-sm font-bold thai-text">AI มั่นใจ {p.confidence_score !== null && p.confidence_score !== undefined ? (p.confidence_score * 100).toFixed(0) : '-'}%</span>
                              </div>
                              <p className="text-2xl font-black text-slate-900 mb-2 thai-text break-words">{p.name_th}</p>
                              <p className="text-sm text-slate-500 font-medium break-words">หลังทำความสะอาด: {p.metadata?.clean_name}</p>
                              {renderEvidenceBadges(p)}

                              {activeTab === 'category' && (
                                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-4 mb-5">
                                  <label className="text-sm font-bold text-slate-600 space-y-1">
                                    <span>ราคาขาย (฿)</span>
                                    <input
                                      type="number"
                                      min="0"
                                      step="0.01"
                                      data-testid={`verify-price-${p.id}`}
                                      value={edits[p.id]?.price ?? (p.price !== null && p.price !== undefined ? String(p.price) : '')}
                                      onChange={(e) => updateEdit(p.id, 'price', e.target.value)}
                                      placeholder="0.00"
                                      className={`w-full px-3 py-2.5 min-h-[44px] rounded-xl border border-slate-200 text-sm font-medium text-slate-900 ${FOCUS_RING}`}
                                    />
                                  </label>
                                  <label className="text-sm font-bold text-slate-600 space-y-1">
                                    <span>หน่วยนับ</span>
                                    <input
                                      type="text"
                                      data-testid={`verify-unit-${p.id}`}
                                      value={edits[p.id]?.unit_name ?? (p.unit_name || '')}
                                      onChange={(e) => updateEdit(p.id, 'unit_name', e.target.value)}
                                      placeholder="ชิ้น / ขวด / กล่อง"
                                      className={`w-full px-3 py-2.5 min-h-[44px] rounded-xl border border-slate-200 text-sm font-medium text-slate-900 ${FOCUS_RING}`}
                                    />
                                  </label>
                                  <label className="text-sm font-bold text-slate-600 space-y-1">
                                    <span>บาร์โค้ด</span>
                                    <input
                                      type="text"
                                      data-testid={`verify-barcode-${p.id}`}
                                      value={edits[p.id]?.barcode ?? (p.barcode || '')}
                                      onChange={(e) => updateEdit(p.id, 'barcode', e.target.value)}
                                      placeholder="EAN-13 / รหัสแท่ง"
                                      className={`w-full px-3 py-2.5 min-h-[44px] rounded-xl border border-slate-200 text-sm font-mono text-slate-900 ${FOCUS_RING}`}
                                    />
                                  </label>
                                </div>
                              )}
                              
                              <div className="flex flex-wrap items-center gap-4 mt-4">
                                <div className="flex items-center gap-3 bg-slate-50 px-6 py-3 rounded-2xl border border-slate-200">
                                  <Tag className="w-4 h-4 text-emerald-600" aria-hidden="true" />
                                  <span className="text-sm font-bold text-slate-800 thai-text">AI แนะนำ: {p.metadata?.suggested_category}</span>
                                </div>
                                <ArrowRight className="w-4 h-4 text-slate-400" aria-hidden="true" />
                                <select
                                  data-testid="category-select"
                                  disabled={busyId === p.id}
                                  aria-label={`เลือกหมวดหมู่สำหรับ ${p.name_th}`}
                                  className={`px-6 py-3 min-h-[44px] bg-white border border-slate-300 rounded-2xl text-sm font-bold text-slate-800 outline-none disabled:opacity-40 cursor-pointer ${FOCUS_RING}`}
                                  defaultValue={p.category_id || ''}
                                  onChange={(e) => {
                                    updateEdit(p.id, 'category_id', e.target.value)
                                    void handleCategoryConfirm(p.id, e.target.value)
                                  }}
                                >
                                  <option value="">เลือกหมวดหมู่ที่ถูกต้อง...</option>
                                  {taxonomy.map(t => (
                                    <option key={t.id} value={t.id}>{t.name_th}</option>
                                  ))}
                                </select>
                              </div>
                            </div>
                            <div className="lg:ml-8">
                              <button
                                type="button"
                                onClick={() => handleCategoryConfirm(p.id, (edits[p.id]?.category_id ?? p.category_id) || '')}
                                disabled={busyId === p.id}
                                data-testid="confirm-category-btn"
                                aria-label={`ยืนยันหมวดหมู่นี้สำหรับ ${p.name_th}`}
                                className={`px-8 py-4 bg-emerald-600 text-white rounded-[20px] font-bold text-sm shadow-md hover:bg-emerald-700 transition-all flex items-center gap-3 disabled:opacity-40 ${FOCUS_RING}`}
                              >
                                <Save className="w-5 h-5" aria-hidden="true" />
                                ยืนยันหมวดนี้
                              </button>
                            </div>
                          </div>
                        </div>
                        ))}
                      </>
                    )}
                  </div>
                )}

                {(stats[activeTab] > PAGE_SIZE || page > 0) && (
                  <div className="flex items-center justify-between bg-white rounded-2xl px-6 py-4 border border-slate-200 shadow-sm mt-6">
                    <span className="text-sm font-bold text-slate-600" data-testid="verify-page-indicator">
                      หน้า {page + 1} / {totalPages} (ทั้งหมด {stats[activeTab]} รายการ)
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        data-testid="verify-prev-page"
                        disabled={page === 0 || loading}
                        onClick={() => {
                          setPage(p => Math.max(0, p - 1))
                          setSelectedIds([])
                        }}
                        className={`px-4 py-2 min-h-[44px] rounded-xl border border-slate-200 text-sm font-bold text-slate-700 hover:bg-slate-50 disabled:opacity-40 ${FOCUS_RING}`}
                      >
                        ก่อนหน้า
                      </button>
                      <button
                        type="button"
                        data-testid="verify-next-page"
                        disabled={(page + 1) * PAGE_SIZE >= stats[activeTab] || loading}
                        onClick={() => {
                          setPage(p => p + 1)
                          setSelectedIds([])
                        }}
                        className={`px-4 py-2 min-h-[44px] rounded-xl border border-slate-200 text-sm font-bold text-slate-700 hover:bg-slate-50 disabled:opacity-40 ${FOCUS_RING}`}
                      >
                        ถัดไป
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
