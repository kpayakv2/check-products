'use client'

import { useState, useEffect, useRef } from 'react'
import { useRouter } from 'next/navigation'
import { UserIcon, LogOutIcon } from 'lucide-react'
import { motion, AnimatePresence } from 'framer-motion'
import { FOCUS_RING } from '@/components/ui/Modal'

interface HeaderProps {
  title?: string
  subtitle?: string
}

export default function Header({ title = 'แดชบอร์ด', subtitle }: HeaderProps) {
  const router = useRouter()
  const [showUserMenu, setShowUserMenu] = useState(false)
  const userMenuButtonRef = useRef<HTMLButtonElement | null>(null)

  // Esc key listener to close the dropdown and restore focus
  useEffect(() => {
    if (!showUserMenu) return

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        setShowUserMenu(false)
        userMenuButtonRef.current?.focus()
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [showUserMenu])

  // ระบบนี้ไม่มีบัญชีผู้ใช้ — "ออกจากระบบ" แปลว่าลบคุกกี้ปลดล็อกที่ทุกคนใช้ร่วมกันทิ้ง
  // แล้วพากลับไปหน้ากรอกรหัส ดู CLAUDE.md → Authentication
  const handleLogout = async () => {
    await fetch('/api/lock', { method: 'POST' })
    router.push('/unlock')
    router.refresh()
  }


  return (
    <header className="bg-white/70 backdrop-blur-lg border-b border-slate-200/50 sticky top-0 z-30">
      <div className="px-4 sm:px-6 lg:px-8 py-2 sm:py-5">
        <div className="flex items-center justify-between">
          {/* Title Section */}
          {/* pl-14: เว้นที่ให้ปุ่ม ☰ ของ Sidebar ที่ลอยอยู่มุมซ้ายบนบนจอเล็ก */}
          <div className="flex-1 min-w-0 pl-14 lg:pl-0">
            <h1 className="text-xl sm:text-2xl font-extrabold text-slate-900 tracking-tight thai-text">
              {title}
            </h1>
            {subtitle && (
              <p className="text-xs font-bold text-indigo-500 uppercase tracking-widest mt-1.5 thai-text">
                {subtitle}
              </p>
            )}
          </div>

          {/* Actions Section */}
          <div className="flex items-center space-x-4">
            {/* User Menu */}
            <div className="relative">
              <button
                ref={userMenuButtonRef}
                onClick={() => setShowUserMenu(!showUserMenu)}
                aria-label="เมนูผู้ใช้งาน"
                aria-expanded={showUserMenu}
                className={`
                  flex items-center space-x-3 p-1.5 pr-4 rounded-2xl transition-all duration-300 ${FOCUS_RING}
                  ${showUserMenu ? 'bg-indigo-50 shadow-sm' : 'hover:bg-slate-50'}
                `}
              >
                <div className="w-9 h-9 bg-gradient-to-br from-indigo-500 to-indigo-600 rounded-xl flex items-center justify-center shadow-md shadow-indigo-200">
                  <UserIcon className="h-5 w-5 text-white" aria-hidden="true" />
                </div>
                <div className="hidden md:block text-left">
                  <p className="text-sm font-bold text-slate-900 thai-text leading-tight">
                    ผู้ดูแลระบบ
                  </p>
                  <p className="text-xs font-bold text-indigo-500 uppercase tracking-tight">
                    Admin
                  </p>
                </div>
              </button>

              {/* User Dropdown */}
              <AnimatePresence>
                {showUserMenu && (
                  <motion.div
                    initial={{ opacity: 0, scale: 0.95, y: -10 }}
                    animate={{ opacity: 1, scale: 1, y: 0 }}
                    exit={{ opacity: 0, scale: 0.95, y: -10 }}
                    className="absolute right-0 mt-2 w-48 bg-white rounded-xl shadow-premium border border-gray-200 z-50"
                  >
                    <div className="py-2">
                      <button
                        onClick={handleLogout}
                        className={`flex items-center w-full px-4 py-2 text-sm text-rose-600 hover:bg-rose-50 transition-colors duration-150 ${FOCUS_RING}`}
                      >
                        <LogOutIcon className="h-4 w-4 mr-3 text-rose-500" aria-hidden="true" />
                        <span className="thai-text">ออกจากระบบ</span>
                      </button>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </div>
      </div>

      {/* Click outside to close the dropdown */}
      {showUserMenu && (
        <div 
          className="fixed inset-0 z-20" 
          aria-hidden="true"
          onClick={() => {
            setShowUserMenu(false)
          }}
        />
      )}
    </header>
  )
}

