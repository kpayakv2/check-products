'use client'

import { useState, useEffect } from 'react'
import { 
  BrainCircuitIcon, 
  Trash2Icon, 
  CheckCircle2Icon,
  SearchIcon,
  RefreshCcwIcon
} from 'lucide-react'
import { motion } from 'framer-motion'
import { toast } from 'react-hot-toast'
import { supabase } from '@/utils/supabase'
import { FOCUS_RING } from '@/components/ui/Modal'
import { useConfirm } from '@/components/ui/ConfirmDialog'
import type { KeywordRule } from '@/types'


export default function AutoLearnTab() {
  const { ask, dialog: confirmDialog } = useConfirm()
  const [rules, setRules] = useState<KeywordRule[]>([])
  const [isLoading, setIsLoading] = useState(true)
  const [searchTerm, setSearchTerm] = useState('')
  const [deletingId, setDeletingId] = useState<string | null>(null)

  useEffect(() => {
    fetchAutoLearnedRules()
  }, [])

  const fetchAutoLearnedRules = async () => {
    try {
      setIsLoading(true)
      const { data, error } = await supabase
        .from('keyword_rules')
        .select('*, taxonomy_nodes(name_th)')
        .eq('match_type', 'auto_learned')
        .order('created_at', { ascending: false })

      if (error) throw error
      setRules(data || [])
    } catch (error) {
      console.error('Error fetching rules:', error)
    } finally {
      setIsLoading(false)
    }
  }

  /**
   * ลบผ่าน route ที่ใช้ service role — ลบด้วย anon key ได้ 204 กลับมาโดยไม่มีแถวไหนหาย
   * (RLS กรองแถวทิ้งก่อน) แล้วการ์ดก็หายจากจอไปทั้งที่กฎยังอยู่ในฐานข้อมูล
   */
  const deleteRule = async (rule: KeywordRule) => {
    const ok = await ask({
      title: `ลบกฎคำสำคัญของ "${rule.taxonomy_nodes?.name_th || rule.code}"?`,
      message: 'ตัวจัดหมวดจะไม่ใช้กฎนี้อีก และกู้คืนไม่ได้',
      confirmLabel: 'ลบกฎ'
    })
    if (!ok) return
    const id = rule.id

    setDeletingId(id)
    try {
      const response = await fetch(`/api/keyword-rules/${id}`, { method: 'DELETE' })
      const payload = await response.json()
      if (!response.ok || !payload.success) {
        throw new Error(payload.error || 'ลบไม่สำเร็จ')
      }

      setRules(current => current.filter(r => r.id !== id))
      toast.success('ลบกฎเรียบร้อย')
    } catch (error) {
      toast.error(error instanceof Error ? error.message : 'เกิดข้อผิดพลาดในการลบ')
    } finally {
      setDeletingId(null)
    }
  }

  const filteredRules = rules.filter(rule => 
    rule.keywords.some(k => k.toLowerCase().includes(searchTerm.toLowerCase())) ||
    rule.taxonomy_nodes?.name_th.includes(searchTerm)
  )

  return (
    <div className="h-full bg-gray-50 font-sans">
      {confirmDialog}
      <div className="flex-1 flex flex-col overflow-hidden relative">
        <div className="flex-1 overflow-x-hidden overflow-y-auto p-4 sm:p-6 lg:p-10 relative z-10">
          <div className="max-w-6xl mx-auto">
            {/* Header Section */}
            <div className="flex items-center justify-between gap-4 mb-6 lg:mb-10">
              <p className="text-slate-600 text-sm font-medium thai-text">
                คำสำคัญที่ AI เรียนรู้จากการยืนยันข้อมูลของคุณ
              </p>

              <button 
                type="button"
                aria-label="รีเฟรชข้อมูล"
                onClick={fetchAutoLearnedRules}
                className={`flex items-center gap-2 px-4 sm:px-6 min-h-[44px] shrink-0 bg-white border border-slate-200 rounded-2xl text-sm font-bold text-slate-700 hover:bg-slate-50 transition-all shadow-sm ${FOCUS_RING}`}
              >
                <RefreshCcwIcon className={`w-4 h-4 ${isLoading ? 'motion-safe:animate-spin' : ''}`} aria-hidden="true" />
                รีเฟรชข้อมูล
              </button>
            </div>

            {/* Stats Mini cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 lg:gap-6 mb-6 lg:mb-10">
               <div className="premium-card p-6 bg-white border border-slate-200">
                  <p className="text-sm font-bold text-slate-600 uppercase tracking-wider mb-1">กฎทั้งหมด (Total Rules)</p>
                  <p className="text-3xl font-black text-slate-900">{rules.length}</p>
               </div>
               <div className="premium-card p-6 bg-white border border-slate-200">
                  <p className="text-sm font-bold text-slate-600 uppercase tracking-wider mb-1">คำสำคัญทั้งหมด (Total Keywords)</p>
                  <p className="text-3xl font-black text-indigo-700">
                    {rules.reduce((acc, curr) => acc + (curr.keywords?.length || 0), 0)}
                  </p>
               </div>
               <div className="premium-card p-6 bg-indigo-600 border-none shadow-xl shadow-indigo-100">
                  <p className="text-sm font-bold text-indigo-200 uppercase tracking-wider mb-1">AI Status</p>
                  <div className="flex items-center gap-2 text-white">
                    <BrainCircuitIcon className="w-5 h-5 motion-safe:animate-pulse" aria-hidden="true" />
                    <span className="text-lg font-black italic tracking-widest">Active & Learning</span>
                  </div>
               </div>
            </div>

            {/* Search Bar */}
            <div className="relative mb-8 group">
              <label htmlFor="autolearn-search" className="sr-only">
                ค้นหาคำสำคัญหรือหมวดหมู่
              </label>
              <SearchIcon className="absolute left-6 top-1/2 -translate-y-1/2 w-5 h-5 text-slate-400 group-focus-within:text-indigo-600 transition-colors pointer-events-none" aria-hidden="true" />
              <input 
                id="autolearn-search"
                type="text" 
                placeholder="ค้นหาตาม Keyword หรือหมวดหมู่..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className={`w-full pl-16 pr-6 py-4 bg-white border border-slate-200 rounded-[24px] text-slate-900 font-medium placeholder:text-slate-400 ${FOCUS_RING} transition-all shadow-sm thai-text text-sm`}
              />
            </div>

            {/* Rules Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6" aria-live="polite">
              {filteredRules.map((rule, idx) => (
                <motion.div
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: idx * 0.05 }}
                  key={rule.id}
                  className="premium-card p-8 bg-white border border-slate-200 hover:shadow-xl transition-all group focus-within:border-indigo-300"
                >
                  <div className="flex justify-between items-start mb-6">
                    <div className="min-w-0">
                      <span className="px-3 py-1 bg-emerald-100 text-emerald-900 border border-emerald-300 text-sm font-bold rounded-full uppercase tracking-wider">
                        Learned {rule.created_at ? new Date(rule.created_at).toLocaleDateString('th-TH') : '-'}
                      </span>
                      <h3 className="text-xl font-black text-slate-900 mt-3 tracking-tight truncate thai-text">
                        {rule.taxonomy_nodes?.name_th || 'ไม่ระบุหมวดหมู่'}
                      </h3>
                      <p className="text-sm font-bold text-slate-500 uppercase tracking-wider mt-1">{rule.code}</p>
                    </div>
                    <button
                      type="button"
                      onClick={() => deleteRule(rule)}
                      disabled={deletingId === rule.id}
                      data-testid="delete-rule"
                      aria-label={`ลบกฎคำสำคัญสำหรับ ${rule.taxonomy_nodes?.name_th || rule.code}`}
                      className={`p-3 text-slate-400 hover:text-rose-600 hover:bg-rose-50 rounded-2xl transition-all reveal-on-hover disabled:opacity-40 ${FOCUS_RING}`}
                    >
                      <Trash2Icon className="w-5 h-5" aria-hidden="true" />
                    </button>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    {rule.keywords?.map((kw, i) => (
                      <span 
                        key={i}
                        className="px-4 py-2 bg-slate-50 text-slate-800 text-sm font-bold rounded-xl border border-slate-200 flex items-center gap-2 group/kw hover:bg-white hover:border-indigo-300 transition-all thai-text cursor-default"
                      >
                        <CheckCircle2Icon className="w-3.5 h-3.5 text-indigo-600" aria-hidden="true" />
                        {kw}
                      </span>
                    ))}
                  </div>
                </motion.div>
              ))}

              {filteredRules.length === 0 && !isLoading && (
                <div className="col-span-full py-20 flex flex-col items-center justify-center bg-white rounded-[40px] border border-dashed border-slate-200">
                  <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mb-6 text-slate-400">
                    <SearchIcon className="w-10 h-10" aria-hidden="true" />
                  </div>
                  <p className="text-slate-600 font-bold uppercase tracking-wider text-sm">ไม่พบคำสำคัญที่ค้นหา (No auto-learned keywords found)</p>
                  <p className="text-slate-500 mt-2 thai-text text-sm">เริ่มอนุมัติสินค้าเพื่อสอน AI ของคุณ!</p>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
