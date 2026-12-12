'use client'

import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { toast } from 'react-hot-toast'
import Sidebar from '@/components/Layout/Sidebar'
import Header from '@/components/Layout/Header'
import { 
  SettingsIcon,
  CodeIcon,
  SearchIcon,
  SaveIcon,
  AlertCircleIcon,
  CheckCircleIcon,
  Trash2Icon,
  ActivityIcon,
  DownloadIcon,
  ZapIcon,
  XIcon
} from 'lucide-react'
import { DatabaseService } from '@/utils/supabase'
import { FOCUS_RING } from '@/components/ui/Modal'
import { useConfirm } from '@/components/ui/ConfirmDialog'
import type { KeywordRule, RegexRuleRow, SystemSettings } from '@/types'

const AI_PROVIDER_LABELS = { openai: 'OpenAI', huggingface: 'Hugging Face', local: 'ในเครื่อง' } as const

export default function SettingsPage() {
  const { ask, dialog: confirmDialog } = useConfirm()
  const [activeTab, setActiveTab] = useState<'regex' | 'keywords' | 'system' | 'export'>('regex')
  const [regexRules, setRegexRules] = useState<RegexRuleRow[]>([])
  const [keywordRules, setKeywordRules] = useState<KeywordRule[]>([])
  const [systemSettings, setSystemSettings] = useState<SystemSettings>({
    search: {
      vectorSearchEnabled: true,
      textSearchEnabled: true,
      hybridSearchEnabled: true,
      defaultSearchType: 'hybrid',
      maxResults: 50,
      confidenceThreshold: 0.5
    },
    processing: {
      batchSize: 100,
      maxConcurrentJobs: 5,
      retryAttempts: 3,
      timeoutSeconds: 30
    },
    ai: {
      embeddingModel: 'paraphrase-multilingual-MiniLM-L12-v2',
      apiProvider: 'local',
      maxTokens: 4000,
      temperature: 0.1
    },
    ui: {
      theme: 'light',
      language: 'th',
      itemsPerPage: 20,
      enableAnimations: true
    }
  })

  const [deletingRuleId, setDeletingRuleId] = useState<string | null>(null)
  const [testInput, setTestInput] = useState('')
  const [testResults, setTestResults] = useState<any[]>([])
  const [isLoading, setIsLoading] = useState(false)

  // Load data on mount
  useEffect(() => {
    loadRules()
    loadSystemSettings()
  }, [])

  const loadRules = async () => {
    try {
      setIsLoading(true)
      // Load regex and keyword rules from database
      const [regexData, keywordData] = await Promise.all([
        DatabaseService.getRegexRules(),
        DatabaseService.getKeywordRules()
      ])
      setRegexRules(regexData || [])
      setKeywordRules(keywordData || [])
    } catch (error) {
      toast.error('Failed to load rules')
      console.error(error)
    } finally {
      setIsLoading(false)
    }
  }

  const loadSystemSettings = async () => {
    try {
      // ผ่าน API route ที่ใช้ service role — anon key อ่านตารางนี้ไม่ได้ (RLS)
      const response = await fetch('/api/settings')
      if (response.status === 401) {
        // เส้นทางนี้อ่านผ่าน service role ข้าม RLS จึงต้องปลดล็อกก่อน
        throw new Error('ยังไม่ได้ปลดล็อกระบบ — เปิดหน้า /unlock แล้วใส่รหัสก่อนจึงจะโหลดค่าตั้งค่าได้')
      }
      if (!response.ok) throw new Error(`โหลดค่าตั้งค่าไม่สำเร็จ (${response.status})`)
      const body = await response.json()
      if (body.data) {
        setSystemSettings(body.data)
      }
    } catch (error) {
      console.error('Failed to load system settings:', error)
      toast.error(error instanceof Error ? error.message : 'โหลดค่าตั้งค่าไม่สำเร็จ')
    }
  }

  const saveSystemSettings = async () => {
    try {
      const response = await fetch('/api/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(systemSettings)
      })
      if (!response.ok) throw new Error(`บันทึกไม่สำเร็จ (${response.status})`)
      toast.success('System settings saved')
    } catch (error) {
      toast.error('Failed to save system settings')
      console.error(error)
    }
  }

  const testRegexRule = (rule: RegexRuleRow, input: string) => {
    try {
      const regex = new RegExp(rule.pattern, rule.flags ?? undefined)
      const matches = input.match(regex)
      return {
        matches: matches || [],
        isMatch: !!matches,
        error: null
      }
    } catch (error) {
      return {
        matches: [],
        isMatch: false,
        error: (error as Error).message
      }
    }
  }

  const testKeywordRule = (rule: KeywordRule, input: string) => {
    const lowerInput = input.toLowerCase()
    const matchedKeywords: string[] = []

    rule.keywords.forEach(keyword => {
      const lowerKeyword = keyword.toLowerCase()
      let isMatch = false

      switch (rule.match_type) {
        case 'exact':
          isMatch = lowerInput === lowerKeyword
          break
        case 'contains':
          isMatch = lowerInput.includes(lowerKeyword)
          break
        case 'fuzzy':
          // Simple fuzzy matching (Levenshtein distance)
          const distance = levenshteinDistance(lowerInput, lowerKeyword)
          isMatch = distance <= Math.max(1, Math.floor(lowerKeyword.length * 0.2))
          break
      }

      if (isMatch) {
        matchedKeywords.push(keyword)
      }
    })

    return {
      matchedKeywords,
      isMatch: matchedKeywords.length > 0,
      confidence: matchedKeywords.length / rule.keywords.length
    }
  }

  const levenshteinDistance = (str1: string, str2: string): number => {
    const matrix = Array(str2.length + 1).fill(null).map(() => Array(str1.length + 1).fill(null))

    for (let i = 0; i <= str1.length; i++) matrix[0][i] = i
    for (let j = 0; j <= str2.length; j++) matrix[j][0] = j

    for (let j = 1; j <= str2.length; j++) {
      for (let i = 1; i <= str1.length; i++) {
        const indicator = str1[i - 1] === str2[j - 1] ? 0 : 1
        matrix[j][i] = Math.min(
          matrix[j][i - 1] + 1,
          matrix[j - 1][i] + 1,
          matrix[j - 1][i - 1] + indicator
        )
      }
    }

    return matrix[str2.length][str1.length]
  }

  const runTests = () => {
    if (!testInput.trim()) {
      toast.error('Please enter test input')
      return
    }

    const results: any[] = []

    if (activeTab === 'regex') {
      regexRules.forEach(rule => {
        if (rule.is_active) {
          const result = testRegexRule(rule, testInput)
          results.push({
            rule,
            type: 'regex',
            ...result
          })
        }
      })
    } else if (activeTab === 'keywords') {
      keywordRules.forEach(rule => {
        if (rule.is_active) {
          const result = testKeywordRule(rule, testInput)
          results.push({
            rule,
            type: 'keyword',
            ...result
          })
        }
      })
    }

    setTestResults(results)
  }

  const exportRules = () => {
    const data = {
      regexRules,
      keywordRules,
      systemSettings,
      exportedAt: new Date().toISOString()
    }

    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `taxonomy-rules-${new Date().toISOString().split('T')[0]}.json`
    a.click()
    URL.revokeObjectURL(url)
    toast.success('Rules exported successfully')
  }

  /**
   * ลบผ่าน route ที่ใช้ service role (ตัวเดียวกับแท็บเรียนรู้ของ AI) — route สั่ง FastAPI
   * โหลดกฎใหม่ให้ด้วย การ์ดหายจากจอเฉพาะเมื่อ route ยืนยันว่าลบแถวได้จริง
   */
  const deleteKeywordRule = async (rule: KeywordRule) => {
    const ok = await ask({
      title: `ลบกฎ "${rule.name}"?`,
      message: 'ตัวจัดหมวดจะไม่ใช้กฎนี้อีก และกู้คืนไม่ได้',
      confirmLabel: 'ลบกฎ'
    })
    if (!ok) return

    setDeletingRuleId(rule.id)
    try {
      const response = await fetch(`/api/keyword-rules/${rule.id}`, { method: 'DELETE' })
      const payload = await response.json()
      if (!response.ok || !payload.success) {
        throw new Error(payload.error || 'ลบไม่สำเร็จ')
      }
      setKeywordRules(current => current.filter(r => r.id !== rule.id))
      toast.success('ลบกฎเรียบร้อย')
    } catch (error) {
      toast.error(error instanceof Error ? error.message : 'ลบไม่สำเร็จ')
    } finally {
      setDeletingRuleId(null)
    }
  }

  const tabs = [
    { id: 'regex', name: 'Regex Rules', icon: SearchIcon },
    { id: 'keywords', name: 'Keyword Rules', icon: CodeIcon },
    { id: 'system', name: 'System Settings', icon: SettingsIcon },
    { id: 'export', name: 'Export', icon: DownloadIcon }
  ]

  const handleTabKeyDown = (e: React.KeyboardEvent, index: number) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault()
      const nextIndex = (index + 1) % tabs.length
      setActiveTab(tabs[nextIndex].id as any)
      document.getElementById(`settings-tab-${tabs[nextIndex].id}`)?.focus()
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault()
      const prevIndex = (index - 1 + tabs.length) % tabs.length
      setActiveTab(tabs[prevIndex].id as any)
      document.getElementById(`settings-tab-${tabs[prevIndex].id}`)?.focus()
    } else if (e.key === 'Home') {
      e.preventDefault()
      setActiveTab(tabs[0].id as any)
      document.getElementById(`settings-tab-${tabs[0].id}`)?.focus()
    } else if (e.key === 'End') {
      e.preventDefault()
      setActiveTab(tabs[tabs.length - 1].id as any)
      document.getElementById(`settings-tab-${tabs[tabs.length - 1].id}`)?.focus()
    }
  }

  return (
    <div className="flex h-screen bg-gray-50 font-sans">
      {confirmDialog}
      <Sidebar />
      
      <div className="flex-1 flex flex-col overflow-hidden">
        <Header title="ตั้งค่า" />
        
        <main className="flex-1 overflow-x-hidden overflow-y-auto p-4 sm:p-6 lg:p-8 relative">
          {/* Decorative Background Elements */}
          <div className="absolute top-0 right-0 w-[500px] h-[500px] bg-indigo-50/50 rounded-full blur-[120px] -mr-48 -mt-48 pointer-events-none" />
          <div className="absolute bottom-10 left-10 w-[300px] h-[300px] bg-emerald-50/50 rounded-full blur-[100px] pointer-events-none" />

          <div className="max-w-7xl mx-auto relative z-10">
            {/* Tab Navigation */}
            <div 
              role="tablist"
              aria-label="การตั้งค่าระบบ"
              className="mb-6 lg:mb-10 p-1.5 bg-slate-100 rounded-3xl flex flex-wrap w-fit max-w-full gap-1 border border-slate-200/60 shadow-inner"
            >
              {tabs.map((tab, index) => {
                const Icon = tab.icon
                const isActive = activeTab === tab.id
                return (
                  <button
                    key={tab.id}
                    id={`settings-tab-${tab.id}`}
                    role="tab"
                    type="button"
                    aria-selected={isActive}
                    aria-controls={`settings-panel-${tab.id}`}
                    tabIndex={isActive ? 0 : -1}
                    onClick={() => setActiveTab(tab.id as any)}
                    onKeyDown={(e) => handleTabKeyDown(e, index)}
                    className={`
                      relative flex items-center px-4 py-3 min-h-[44px] rounded-2xl text-xs font-black uppercase tracking-widest transition-all duration-300 ${FOCUS_RING}
                      ${isActive
                        ? 'text-indigo-600'
                        : 'text-slate-600 hover:text-slate-900'
                      }
                    `}
                  >
                    {isActive && (
                      <motion.div
                        layoutId="active-tab-indicator"
                        className="absolute inset-0 bg-white rounded-2xl shadow-sm border border-indigo-100/50"
                        transition={{ type: "spring", bounce: 0.2, duration: 0.6 }}
                      />
                    )}
                    <span className="relative z-10 flex items-center gap-2">
                      <Icon className="w-4 h-4" aria-hidden="true" />
                      <span className={`text-xs font-bold uppercase tracking-wider transition-colors ${isActive ? 'text-indigo-700' : 'text-slate-600'}`}>
                        {tab.name}
                      </span>
                    </span>
                  </button>
                )
              })}
            </div>

            {/* Content Container */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 items-start">
              {/* Dynamic Content Panel */}
              <div className="lg:col-span-2">
                <AnimatePresence mode="wait">
                  <motion.div
                    key={activeTab}
                    role="tabpanel"
                    id={`settings-panel-${activeTab}`}
                    aria-labelledby={`settings-tab-${activeTab}`}
                    tabIndex={0}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -10 }}
                    transition={{ duration: 0.3 }}
                    className="premium-card p-4 sm:p-10 bg-white/60 backdrop-blur-xl border border-white focus:outline-none"
                  >
                    {/* Regex Rules Tab */}
                    {activeTab === 'regex' && (
                      <div className="space-y-8">
                        <div className="flex items-center justify-between">
                          <div>
                            <h2 className="text-2xl font-black text-slate-800 tracking-tight uppercase">Regular Expression Engine</h2>
                            <p className="text-sm font-medium text-slate-600 thai-text">กำหนดกฎสำหรับการแยกคุณลักษณะสินค้าจากข้อความอัตโนมัติ</p>
                          </div>
                        </div>

                        <div role="note" className="flex items-start gap-3 p-4 bg-amber-50 border border-amber-200 rounded-2xl">
                          <AlertCircleIcon className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" aria-hidden="true" />
                          <p className="text-sm font-medium text-amber-900 thai-text leading-relaxed">
                            กฎชุดนี้ยังไม่ได้ใช้ตอนจัดหมวดสินค้า — ดูและลองกับช่องทดสอบด้านข้างได้อย่างเดียว
                          </p>
                        </div>

                        <div className="grid grid-cols-1 gap-6">
                          {regexRules.map((rule) => (
                            <div 
                              key={rule.id}
                              className="bg-white/80 rounded-[32px] p-4 sm:p-8 border border-slate-100 group hover:border-indigo-100 transition-all duration-300 shadow-sm hover:shadow-xl hover:shadow-indigo-100/10"
                            >
                              <div className="flex items-start justify-between gap-3 sm:gap-6">
                                <div className="flex-1 min-w-0">
                                  <div className="flex flex-wrap items-center gap-x-4 gap-y-2 mb-3">
                                    <div className="w-10 h-10 bg-indigo-50 rounded-xl flex items-center justify-center text-indigo-600 border border-indigo-100/50 group-hover:scale-110 transition-transform">
                                      <SearchIcon className="w-5 h-5" aria-hidden="true" />
                                    </div>
                                    <h3 className="text-base sm:text-xl font-extrabold text-slate-800 tracking-tight break-words min-w-0">{rule.name}</h3>
                                    <span className={`px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider border ${
                                      rule.is_active ? 'bg-emerald-100 text-emerald-900 border-emerald-300' : 'bg-slate-100 text-slate-700 border-slate-300'
                                    }`}>
                                      {rule.is_active ? 'Production Ready' : 'DRAFT'}
                                    </span>
                                  </div>
                                  <p className="text-sm font-medium text-slate-600 thai-text leading-relaxed mb-4 sm:mb-6 break-words">{rule.description}</p>
                                  
                                  <div className="flex flex-wrap gap-4 items-center">
                                    <div className="px-4 py-2 bg-slate-900 rounded-2xl flex items-center gap-3 border border-white/10 shadow-lg max-w-full min-w-0">
                                      <span className="text-xs font-bold text-indigo-400 uppercase tracking-wider border-r border-white/10 pr-3">Pattern</span>
                                      <code className="text-sm font-mono font-bold text-indigo-100 break-all min-w-0">{rule.pattern}</code>
                                    </div>
                                  </div>
                                </div>
                                
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Keyword Rules Tab */}
                    {activeTab === 'keywords' && (
                      <div className="space-y-8">
                         <div className="flex items-center justify-between">
                          <div>
                            <h2 className="text-2xl font-black text-slate-800 tracking-tight uppercase">Keyword Logic</h2>
                            <p className="text-sm font-medium text-slate-600 thai-text">ตรรกะสำหรับการจับคูสินค้าด้วยคำสำคัญ (Keyword Mapping)</p>
                          </div>
                        </div>

                        <div className="grid grid-cols-1 gap-6">
                          {keywordRules.map((rule) => (
                            <div 
                              key={rule.id}
                              className="bg-white/80 rounded-[32px] p-4 sm:p-8 border border-slate-100 group hover:border-indigo-100 transition-all duration-300 shadow-sm hover:shadow-xl hover:shadow-indigo-100/10"
                            >
                              <div className="flex items-start justify-between gap-3 sm:gap-6">
                                <div className="flex-1 min-w-0">
                                  <div className="flex flex-wrap items-center gap-x-4 gap-y-2 mb-3">
                                    <div className="w-10 h-10 bg-emerald-50 rounded-xl flex items-center justify-center text-emerald-600 border border-emerald-100/50 group-hover:scale-110 transition-transform">
                                      <CodeIcon className="w-5 h-5" aria-hidden="true" />
                                    </div>
                                    <h3 className="text-base sm:text-xl font-extrabold text-slate-800 tracking-tight break-words min-w-0">{rule.name}</h3>
                                    <span className="px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider bg-indigo-100 text-indigo-900 border border-indigo-300">
                                      {rule.match_type} MATCH
                                    </span>
                                  </div>
                                  <p className="text-sm font-medium text-slate-600 thai-text leading-relaxed mb-4 sm:mb-6 break-words">{rule.description}</p>
                                  
                                  <div className="flex flex-wrap gap-2">
                                    {rule.keywords.slice(0, 10).map((k, i) => (
                                      <span key={i} className="px-3 py-1 bg-slate-100 border border-slate-300 rounded-lg text-sm font-bold text-slate-700">{k}</span>
                                    ))}
                                    {rule.keywords.length > 10 && (
                                      <span className="text-xs font-bold text-slate-500">+{rule.keywords.length - 10} more</span>
                                    )}
                                  </div>
                                </div>
                                <div className="flex flex-col shrink-0 gap-2 reveal-on-hover transition-all">
                                  <button
                                    type="button"
                                    aria-label={`ลบกฎ Keyword ${rule.name}`}
                                    onClick={() => deleteKeywordRule(rule)}
                                    disabled={deletingRuleId === rule.id}
                                    className={`w-11 h-11 disabled:opacity-50 disabled:cursor-wait flex items-center justify-center bg-white rounded-xl text-slate-600 hover:text-rose-600 hover:bg-rose-50 border border-slate-200 hover:border-rose-200 transition-all ${FOCUS_RING}`}
                                  >
                                    <Trash2Icon className="w-4 h-4" aria-hidden="true" />
                                  </button>
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* System Settings Tab */}
                    {activeTab === 'system' && (
                      <div className="space-y-12">
                        <div className="flex items-center justify-between">
                          <div>
                            <h2 className="text-2xl font-black text-slate-800 tracking-tight uppercase">Global Policy</h2>
                            <p className="text-sm font-medium text-slate-600 thai-text">คอนฟิกูเรชันหลักสำหรับ AI Engine และ System Behavior</p>
                          </div>
                          <button onClick={saveSystemSettings} className={`btn-premium px-10 ${FOCUS_RING}`}>
                            <SaveIcon className="w-4 h-4 mr-2" aria-hidden="true" />
                            Apply Changes
                          </button>
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-10">
                          <section className="space-y-6">
                            <div className="flex items-center gap-3">
                               <div className="p-2 bg-indigo-50 rounded-xl text-indigo-600 border border-indigo-100/50">
                                  <SearchIcon className="w-5 h-5" aria-hidden="true" />
                               </div>
                               <h3 className="text-lg font-black text-slate-900 tracking-tight uppercase">Search & Indexing</h3>
                            </div>
                            
                            <div className="space-y-4">
                              <div>
                                <label htmlFor="setting-default-search-strategy" className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-2 px-1">
                                  Default Search Strategy
                                </label>
                                <select
                                  id="setting-default-search-strategy"
                                  value={systemSettings.search.defaultSearchType}
                                  onChange={(e) => setSystemSettings(prev => ({
                                    ...prev,
                                    search: { ...prev.search, defaultSearchType: e.target.value as any }
                                  }))}
                                  className={`select-premium w-full text-sm font-bold ${FOCUS_RING}`}
                                >
                                  <option value="vector">Semantic Vector Search</option>
                                  <option value="text">Fuzzy Text Matching</option>
                                  <option value="hybrid">Intelligent Hybrid (AI Recommended)</option>
                                </select>
                              </div>
                              
                              <div className="grid grid-cols-2 gap-4">
                                <div>
                                  <label htmlFor="setting-max-results" className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-2 px-1">
                                    Max Result Cap
                                  </label>
                                  <input
                                    id="setting-max-results"
                                    type="number"
                                    value={systemSettings.search.maxResults}
                                    onChange={(e) => setSystemSettings(prev => ({
                                      ...prev,
                                      search: { ...prev.search, maxResults: parseInt(e.target.value) || 0 }
                                    }))}
                                    className={`input-premium w-full text-sm font-bold ${FOCUS_RING}`}
                                  />
                                </div>
                                <div>
                                  <label htmlFor="setting-confidence-threshold" className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-2 px-1">
                                    Confidence Thres.
                                  </label>
                                  <input
                                    id="setting-confidence-threshold"
                                    type="number" step="0.05"
                                    value={systemSettings.search.confidenceThreshold}
                                    onChange={(e) => setSystemSettings(prev => ({
                                      ...prev,
                                      search: { ...prev.search, confidenceThreshold: parseFloat(e.target.value) || 0 }
                                    }))}
                                    className={`input-premium w-full text-sm font-bold ${FOCUS_RING}`}
                                  />
                                </div>
                              </div>
                            </div>
                          </section>

                          <section className="space-y-6">
                            <div className="flex items-center gap-3">
                               <div className="p-2 bg-emerald-50 rounded-xl text-emerald-600 border border-emerald-100/50">
                                  <ZapIcon className="w-5 h-5" aria-hidden="true" />
                               </div>
                               <h3 className="text-lg font-black text-slate-900 tracking-tight uppercase">AI Engine Settings</h3>
                            </div>

                            <div className="space-y-4">
                              <div>
                                <label htmlFor="setting-active-model" className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-2 px-1">
                                  Active Model
                                </label>
                                <select
                                  id="setting-active-model"
                                  value={systemSettings.ai.embeddingModel}
                                  onChange={(e) => setSystemSettings(prev => ({
                                    ...prev,
                                    ai: { ...prev.ai, embeddingModel: e.target.value }
                                  }))}
                                  className={`select-premium w-full text-sm font-bold ${FOCUS_RING}`}
                                >
                                  <option value="paraphrase-multilingual-MiniLM-L12-v2">OpenAI Ada-V2</option>
                                  <option value="multilingual-e5-large">Multilingual E5 Large</option>
                                </select>
                              </div>
                              
                              <div>
                                <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-2 px-1">
                                  Preference Provider
                                </label>
                                <div role="radiogroup" aria-label="Preference Provider" className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                                  {(['openai', 'huggingface', 'local'] as const).map((provider) => (
                                    <button
                                      key={provider}
                                      type="button"
                                      role="radio"
                                      aria-checked={systemSettings.ai.apiProvider === provider}
                                      onClick={() => setSystemSettings(prev => ({
                                        ...prev,
                                        ai: { ...prev.ai, apiProvider: provider }
                                      }))}
                                      className={`px-3 py-2 min-h-[44px] rounded-xl text-sm font-bold border transition-all ${FOCUS_RING} ${
                                        systemSettings.ai.apiProvider === provider 
                                          ? 'bg-indigo-600 text-white border-indigo-600 shadow-md shadow-indigo-600/20' 
                                          : 'bg-white text-slate-600 border-slate-200 hover:border-indigo-200 hover:text-slate-900'
                                      }`}
                                    >
                                      {AI_PROVIDER_LABELS[provider]}
                                    </button>
                                  ))}
                                </div>
                              </div>
                            </div>
                          </section>
                        </div>
                      </div>
                    )}

                    {/* Import/Export Tab */}
                    {activeTab === 'export' && (
                      <div className="space-y-12">
                        <div>
                          <h2 className="text-2xl font-black text-slate-800 tracking-tight uppercase mb-2">Workspace Portability</h2>
                          <p className="text-sm font-medium text-slate-600 thai-text">ดาวน์โหลดกฎและค่าตั้งค่าทั้งหมดเป็นไฟล์ JSON เก็บไว้เป็นสำเนา</p>
                        </div>
                        
                        <div className="max-w-md">
                          <div className="bg-white/80 rounded-[40px] p-6 sm:p-8 border border-slate-100 shadow-sm flex flex-col items-center text-center">
                            <div className="w-16 h-16 bg-indigo-50 rounded-3xl flex items-center justify-center text-indigo-600 mb-6 group-hover:scale-110 transition-transform">
                              <DownloadIcon className="w-8 h-8" aria-hidden="true" />
                            </div>
                            <h3 className="text-xl font-bold text-slate-900 tracking-tight uppercase mb-2">Export Library</h3>
                            <p className="text-sm font-medium text-slate-600 thai-text mb-8 px-8">บันทึกกฎทั้งหมดลงไฟล์ JSON สำหรับใช้เป็นชุดข้อมูลสำรองหรือย้ายเครื่อง</p>
                            <button onClick={exportRules} className={`btn-premium w-full justify-center py-4 ${FOCUS_RING}`}>
                              Generate Ruleset Snapshot
                            </button>
                          </div>
                        </div>
                      </div>
                    )}
                  </motion.div>
                </AnimatePresence>
              </div>

              {/* Side Panel - Rule Tester */}
              <div className="lg:col-span-1">
                <div className="premium-card p-0 overflow-hidden bg-white/40 border-indigo-100/30 sticky top-8">
                  <div className="p-8 border-b border-white">
                    <div className="flex items-center gap-3 mb-6">
                       <div className="w-10 h-10 bg-indigo-600 rounded-xl flex items-center justify-center text-white shadow-lg shadow-indigo-600/20">
                          <ActivityIcon className="w-5 h-5" aria-hidden="true" />
                       </div>
                       <div>
                          <h3 className="text-lg font-black text-slate-900 tracking-tight uppercase">Rule Sandbox</h3>
                          <p className="text-xs font-bold text-indigo-600 uppercase tracking-wider">Isolated Environment</p>
                       </div>
                    </div>
                    
                    <div className="space-y-6">
                      <div>
                        <label htmlFor="sandbox-test-input" className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-3 px-1">
                          Source Payload (Single Item)
                        </label>
                        <textarea
                          id="sandbox-test-input"
                          value={testInput}
                          onChange={(e) => setTestInput(e.target.value)}
                          placeholder="วางข้อความชื่อสินค้าสำหรับทดสอบ..."
                          className={`input-premium w-full h-32 text-sm font-semibold thai-text leading-relaxed p-4 bg-white/70 border-slate-200 ${FOCUS_RING}`}
                        />
                      </div>

                      <button
                        type="button"
                        onClick={runTests}
                        className={`btn-premium w-full py-4 text-sm tracking-[0.1em] justify-center group shadow-indigo-600/25 ${FOCUS_RING}`}
                      >
                        <ZapIcon className="w-4 h-4 mr-2 group-hover:motion-safe:animate-pulse" aria-hidden="true" />
                        Execute Core Test
                      </button>
                    </div>
                  </div>

                  {/* Test Results Display */}
                  <div className="p-8 bg-indigo-50/20 min-h-[300px]" aria-live="polite">
                    <div className="flex items-center justify-between mb-6">
                       <h4 className="text-xs font-bold text-slate-600 uppercase tracking-wider px-1">Logic Trace Results</h4>
                       <span className="text-xs font-bold text-indigo-700 bg-white px-2 py-0.5 rounded-md border border-indigo-100">{testResults.length} Hits</span>
                    </div>

                    {testResults.length > 0 ? (
                      <div className="space-y-4">
                        {testResults.map((result, index) => (
                          <div 
                            key={index}
                            className={`p-5 rounded-3xl border shadow-sm relative overflow-hidden group ${
                              result.isMatch ? 'bg-white border-emerald-200 text-emerald-900' : 'bg-white/40 border-slate-200 text-slate-500 opacity-75'
                            }`}
                          >
                            <div className="flex items-center gap-3 relative z-10">
                              {result.isMatch ? (
                                <CheckCircleIcon className="w-4 h-4 text-emerald-600" aria-hidden="true" />
                              ) : (
                                <XIcon className="w-4 h-4 text-slate-400" aria-hidden="true" />
                              )}
                              <span className="font-extrabold text-xs uppercase tracking-tight">{result.rule.name}</span>
                            </div>

                            {result.isMatch && (
                               <div className="mt-4 flex flex-wrap gap-2 relative z-10">
                                  {(result.matches || result.matchedKeywords || []).map((match: string, mI: number) => (
                                     <span key={mI} className="px-2 py-1 bg-emerald-700 text-white rounded-lg text-xs font-bold font-mono shadow-sm">
                                        {match}
                                     </span>
                                  ))}
                               </div>
                            )}
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="flex flex-col items-center justify-center py-20 text-center">
                         <div className="w-16 h-16 bg-white rounded-full flex items-center justify-center shadow-sm border border-slate-100 mb-6">
                            <ActivityIcon className="w-8 h-8 text-indigo-500" aria-hidden="true" />
                         </div>
                         <p className="text-sm font-bold text-slate-500 uppercase tracking-wider leading-relaxed px-4 sm:px-10">
                            ไม่มีกฎที่จับคู่กันได้ (Miss)<br/>กรุณาเพิ่มความเข้มข้นของ Keywords หรือปรับปรุง Regex Pattern
                         </p>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </main>
      </div>

    </div>
  )
}

