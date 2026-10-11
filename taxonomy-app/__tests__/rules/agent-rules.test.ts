/**
 * Mechanical checks for the rules in AGENTS.md that both agents (Claude Code and Antigravity)
 * are bound by. A rule an agent can skim past is a suggestion; a failing test is not.
 *
 * @jest-environment node
 */
import fs from 'fs'
import path from 'path'
import { NextRequest } from 'next/server'

jest.mock('@/utils/internal-auth', () => ({
  SESSION_COOKIE_NAME: 'internal_session',
  isValidSessionCookie: jest.fn(async () => false)
}))

import { middleware } from '@/middleware'

const APP_ROOT = path.resolve(__dirname, '..', '..')
const REPO_ROOT = path.resolve(APP_ROOT, '..')

const walk = (dir: string, keep: (file: string) => boolean): string[] =>
  fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) return entry.name === 'node_modules' ? [] : walk(full, keep)
    return keep(full) ? [full] : []
  })

describe('AGENTS.md size', () => {
  // Antigravity truncates any rule file over 24,000 bytes at a line boundary, silently.
  it('stays under 22,000 bytes so Antigravity never truncates its tail', () => {
    const size = fs.statSync(path.join(REPO_ROOT, 'AGENTS.md')).size
    expect(size).toBeLessThanOrEqual(22_000)
  })
})

describe('API Contract: service-role reads are gated', () => {
  const ADMIN_CLIENT = /@\/utils\/(supabase-admin|admin-db)['"]|\bsupabaseAdmin\b/
  const GET_HANDLER = /export\s+(async\s+function\s+GET\b|const\s+GET\b)/

  const adminReads = walk(path.join(APP_ROOT, 'app', 'api'), (f) => /route\.tsx?$/.test(f))
    .filter((file) => {
      const source = fs.readFileSync(file, 'utf8')
      return GET_HANDLER.test(source) && ADMIN_CLIENT.test(source)
    })
    .map((file) =>
      '/' +
      path
        .relative(path.join(APP_ROOT, 'app'), path.dirname(file))
        .split(path.sep)
        .map((segment) => (segment.startsWith('[') ? '00000000-0000-0000-0000-000000000000' : segment))
        .join('/')
    )

  it('finds the admin-client GET routes it is meant to guard', () => {
    expect(adminReads.length).toBeGreaterThan(0)
  })

  it.each(adminReads)('GET %s without an unlocked session is rejected', async (route) => {
    const response = await middleware(new NextRequest(`http://127.0.0.1:3000${route}`))
    expect(response.status).toBe(401)
  })
})

describe('Rule 8: table types live only in types/', () => {
  const tableNames = (): string[] => {
    const generated = fs.readFileSync(path.join(APP_ROOT, 'types', 'database.types.ts'), 'utf8')
    const publicSchema = generated.slice(generated.indexOf('"public"'))
    const tables = publicSchema.slice(publicSchema.indexOf('Tables:'), publicSchema.indexOf('Views:'))
    return Array.from(tables.matchAll(/"([a-z_]+)":\s*\{\s*Row:/g), (m) => m[1])
  }

  const typeNamesFor = (table: string): string[] => {
    const pascal = table.replace(/(^|_)([a-z])/g, (_, __, c: string) => c.toUpperCase())
    const singular = pascal.replace(/ies$/, 'y').replace(/([^s])s$/, '$1')
    return Array.from(new Set([pascal, singular]))
  }

  it('reads the table list from the generated types', () => {
    expect(tableNames()).toEqual(expect.arrayContaining(['products', 'taxonomy_nodes', 'keyword_rules']))
  })

  it('no file outside types/ declares a type named after a table', () => {
    const names = tableNames().flatMap(typeNamesFor)
    const declaration = new RegExp(`^\\s*(export\\s+)?(interface|type)\\s+(${names.join('|')})\\b`, 'gm')

    const offenders = ['app', 'components', 'utils', 'lib', 'hooks']
      .map((dir) => path.join(APP_ROOT, dir))
      .filter((dir) => fs.existsSync(dir))
      .flatMap((dir) => walk(dir, (f) => /\.tsx?$/.test(f)))
      .flatMap((file) =>
        Array.from(fs.readFileSync(file, 'utf8').matchAll(declaration), (m) =>
          `${path.relative(APP_ROOT, file)}: ${m[3]}`
        )
      )

    expect(offenders).toEqual([])
  })
})
