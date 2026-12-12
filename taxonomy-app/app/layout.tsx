import type { Metadata, Viewport } from 'next'
import { IBM_Plex_Sans_Thai } from 'next/font/google'
import './globals.css'
import { Toaster } from 'react-hot-toast'

// ฟอนต์เดียวทั้งแอป (มีตัวละตินในตัว) — next/font เก็บไฟล์ไว้ในแอป ไม่ดึงจาก Google ตอนเปิดหน้า
// ฟอนต์นี้หนาสุด 700: font-black/extrabold จึงออกมาหนาเท่า font-bold
const plexThai = IBM_Plex_Sans_Thai({
  subsets: ['thai', 'latin'],
  weight: ['300', '400', '500', '600', '700'],
  variable: '--font-plex-thai',
  display: 'swap',
})

export const metadata: Metadata = {
  title: 'Thai Product Taxonomy Manager',
  description: 'ระบบจัดการ Taxonomy และ Synonym สำหรับสินค้าภาษาไทย',
  keywords: ['taxonomy', 'synonym', 'thai', 'product', 'management'],
  authors: [{ name: 'Product Taxonomy Team' }],
}

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="th" className={plexThai.variable}>
      <head>
        <link rel="icon" href="/favicon.ico" />
        <meta name="theme-color" content="#4f46e5" />
      </head>
      <body className="font-sans antialiased">
        <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100">
          {children}
        </div>
        <Toaster 
          position="top-right"
          toastOptions={{
            duration: 4000,
            style: {
              background: '#fff',
              color: '#374151',
              boxShadow: '0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04)',
              border: '1px solid #e5e7eb',
              borderRadius: '12px',
              fontFamily: 'var(--font-plex-thai), system-ui, sans-serif',
            },
            success: {
              iconTheme: {
                primary: '#22c55e',
                secondary: '#fff',
              },
            },
            error: {
              iconTheme: {
                primary: '#ef4444',
                secondary: '#fff',
              },
            },
          }}
        />
      </body>
    </html>
  )
}
