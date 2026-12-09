/**
 * Best-effort server-side hook to refresh FastAPI's in-memory classification cache
 * (`taxonomy_nodes`, `synonyms`, `keyword_rules`, `category_classifier`) after
 * Next.js admin DB mutations. Never throws so DB writes succeed even if FastAPI is offline.
 */
export async function notifyFastApiCacheReload(): Promise<void> {
  if (process.env.NODE_ENV === 'test') return

  const baseUrl = process.env.FASTAPI_URL || 'http://127.0.0.1:8000'
  try {
    const res = await fetch(`${baseUrl}/api/v1/cache/reload`, {
      method: 'POST',
      signal: AbortSignal.timeout(2000),
    })
    if (!res.ok) {
      console.warn(`FastAPI cache reload returned HTTP ${res.status}`)
    }
  } catch (err) {
    console.warn('FastAPI cache reload skipped (service unreachable):', err)
  }
}
