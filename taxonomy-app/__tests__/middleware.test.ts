/**
 * middleware ต้องกั้นทุกคำขอใต้ /api/* (ทั้ง GET และ non-GET รวมถึง proxy rewrites
 * /api/supabase/* และ /api/fastapi/*) ยกเว้นเฉพาะ /api/unlock และ /api/lock
 * เพื่อปิดช่องโหว่ F-001 (อ่าน DB ผ่านเน็ตโดยไม่ปลดล็อก)
 *
 * @jest-environment node
 */
import { NextRequest } from 'next/server'

jest.mock('@/utils/internal-auth', () => ({
  SESSION_COOKIE_NAME: 'internal_session',
  isValidSessionCookie: jest.fn(async (value?: string) => value === 'good-cookie'),
}))

import { middleware } from '@/middleware'

const request = (path: string, init?: { method?: string; cookie?: string }) => {
  const req = new NextRequest(`http://127.0.0.1:3000${path}`, { method: init?.method ?? 'GET' })
  if (init?.cookie) req.cookies.set('internal_session', init.cookie)
  return req
}

describe('middleware — /api/* gate (F-001)', () => {
  it.each([
    '/api/products',
    '/api/keyword-rules',
    '/api/import/history',
    '/api/pos-export',
    '/api/recheck',
    '/api/supabase/rest/v1/products',
    '/api/fastapi/api/v1/health',
  ])('กั้น GET %s เมื่อยังไม่ได้ปลดล็อก (คืน 401)', async (path) => {
    const response = await middleware(request(path))
    expect(response.status).toBe(401)
  })

  it.each([
    '/api/products',
    '/api/keyword-rules',
    '/api/supabase/rest/v1/products',
    '/api/fastapi/api/v1/health',
  ])('ยอมให้ GET %s ผ่านเมื่อมี good-cookie', async (path) => {
    const response = await middleware(request(path, { cookie: 'good-cookie' }))
    expect(response.status).toBe(200)
  })

  it('ยังกั้นการเขียนทุกเส้นทางเหมือนเดิม', async () => {
    const response = await middleware(request('/api/taxonomy', { method: 'POST' }))
    expect(response.status).toBe(401)
  })

  it('ปล่อย /api/unlock ผ่านเสมอ ไม่งั้นปลดล็อกไม่ได้เลย', async () => {
    const response = await middleware(request('/api/unlock', { method: 'POST' }))
    expect(response.status).toBe(200)
  })

  it('ปล่อย /api/lock ผ่านเสมอ แม้คุกกี้จะหมดอายุไปแล้ว ไม่งั้นกด "ออกจากระบบ" ไม่ได้', async () => {
    const response = await middleware(request('/api/lock', { method: 'POST' }))
    expect(response.status).toBe(200)
  })
})

/**
 * หน้าเว็บ (ไม่ใช่ /api/*) ต้องปลดล็อกก่อนเข้าใช้งานเช่นกัน ยกเว้นหน้า /unlock
 */
describe('middleware — หน้าเว็บ (ไม่ใช่ API)', () => {
  it('เด้งไป /unlock เมื่อเข้าหน้าเว็บโดยยังไม่ได้ปลดล็อก', async () => {
    const response = await middleware(request('/'))
    expect(response.status).toBe(307)
    const location = new URL(response.headers.get('location')!)
    expect(location.pathname).toBe('/unlock')
    expect(location.searchParams.get('next')).toBe('/')
  })

  it('จำหน้าที่ตั้งใจจะไปไว้ใน ?next เพื่อพากลับไปที่เดิมหลังปลดล็อก', async () => {
    const response = await middleware(request('/data-quality'))
    const location = new URL(response.headers.get('location')!)
    expect(location.searchParams.get('next')).toBe('/data-quality')
  })

  it('ปล่อยหน้าเว็บผ่านเมื่อปลดล็อกแล้ว', async () => {
    const response = await middleware(request('/', { cookie: 'good-cookie' }))
    expect(response.status).toBe(200)
  })

  it('เข้าหน้า /unlock เองได้เสมอ ไม่งั้นปลดล็อกไม่ได้เลย (วนลูปเด้งไม่รู้จบ)', async () => {
    const response = await middleware(request('/unlock'))
    expect(response.status).toBe(200)
  })
})
