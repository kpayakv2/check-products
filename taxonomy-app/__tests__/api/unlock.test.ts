/**
 * Tests for POST /api/unlock and secret strength / HTTPS cookie flags
 *
 * @jest-environment node
 */
import { NextRequest } from 'next/server'

jest.mock('@/utils/rate-limit', () => ({
  rateLimit: () => ({ check: async () => undefined }),
  getClientIP: () => '127.0.0.1',
}))

import { POST } from '@/app/api/unlock/route'
import { MIN_SECRET_LENGTH, SESSION_COOKIE_NAME } from '@/utils/internal-auth'

const VALID_SECRET = 'correct-office-secret-16chars'

const makeUnlockRequest = (
  body: Record<string, unknown>,
  options?: { url?: string; headers?: Record<string, string> }
) =>
  new NextRequest(options?.url ?? 'http://127.0.0.1:3000/api/unlock', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(options?.headers ?? {}),
    },
    body: JSON.stringify(body),
  })

describe('POST /api/unlock', () => {
  const originalSecret = process.env.INTERNAL_API_SECRET

  afterEach(() => {
    if (originalSecret === undefined) {
      delete process.env.INTERNAL_API_SECRET
    } else {
      process.env.INTERNAL_API_SECRET = originalSecret
    }
  })

  it.each([
    ['undefined', undefined],
    ['empty string', ''],
    ['whitespace only', '                '],
    ['too short (<16 chars)', 'short123'],
    ['legacy dev fallback', 'dev-secret-do-not-use-in-prod'],
  ])('คืน 500 Server misconfigured เมื่อ INTERNAL_API_SECRET เป็น %s', async (_label, badSecret) => {
    expect(MIN_SECRET_LENGTH).toBe(16)
    if (badSecret === undefined) {
      delete process.env.INTERNAL_API_SECRET
    } else {
      process.env.INTERNAL_API_SECRET = badSecret
    }

    const res = await POST(makeUnlockRequest({ secret: badSecret || 'anything' }))
    const data = await res.json()

    expect(res.status).toBe(500)
    expect(data).toEqual({ success: false, error: 'Server misconfigured' })
    expect(res.cookies.get(SESSION_COOKIE_NAME)).toBeUndefined()
  })

  it('คืน 401 เมื่อกรอกรหัสผ่านผิด', async () => {
    process.env.INTERNAL_API_SECRET = VALID_SECRET

    const res = await POST(makeUnlockRequest({ secret: 'wrong-secret-value' }))
    const data = await res.json()

    expect(res.status).toBe(401)
    expect(data.success).toBe(false)
    expect(res.cookies.get(SESSION_COOKIE_NAME)).toBeUndefined()
  })

  it('ตั้ง cookie แบบ secure: false เมื่อใช้งานผ่าน HTTP ในวง LAN', async () => {
    process.env.INTERNAL_API_SECRET = VALID_SECRET

    const res = await POST(
      makeUnlockRequest(
        { secret: VALID_SECRET },
        { url: 'http://192.168.1.80:3000/api/unlock' }
      )
    )
    const data = await res.json()
    const cookie = res.cookies.get(SESSION_COOKIE_NAME)
    const setCookieHeader = res.headers.get('set-cookie') ?? ''

    expect(res.status).toBe(200)
    expect(data).toEqual({ success: true })
    expect(cookie?.value).toMatch(/^[0-9a-f]{64}$/)
    expect(Boolean(cookie?.secure)).toBe(false)
    expect(setCookieHeader).not.toMatch(/;\s*Secure\b/i)
  })

  it('ตั้ง cookie แบบ secure: true เมื่อมี header x-forwarded-proto: https', async () => {
    process.env.INTERNAL_API_SECRET = VALID_SECRET

    const res = await POST(
      makeUnlockRequest(
        { secret: VALID_SECRET },
        {
          url: 'http://127.0.0.1:3000/api/unlock',
          headers: { 'x-forwarded-proto': 'https' },
        }
      )
    )
    const data = await res.json()
    const cookie = res.cookies.get(SESSION_COOKIE_NAME)
    const setCookieHeader = res.headers.get('set-cookie') ?? ''

    expect(res.status).toBe(200)
    expect(data).toEqual({ success: true })
    expect(cookie?.secure).toBe(true)
    expect(setCookieHeader).toMatch(/;\s*Secure\b/i)
  })

  it('ตั้ง cookie แบบ secure: true เมื่อเรียกผ่าน https:// โดยตรง', async () => {
    process.env.INTERNAL_API_SECRET = VALID_SECRET

    const res = await POST(
      makeUnlockRequest(
        { secret: VALID_SECRET },
        { url: 'https://check.smilesboo.com/api/unlock' }
      )
    )
    const cookie = res.cookies.get(SESSION_COOKIE_NAME)

    expect(res.status).toBe(200)
    expect(cookie?.secure).toBe(true)
  })
})
