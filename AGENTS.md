# AGENTS.md — Thai Product Taxonomy Manager & Similarity Checker

This is the canonical rule file for the repo — the one place project rules live. Three agent tools have worked on this codebase: Antigravity IDE reads this file directly (it's the cross-tool context file Antigravity's own docs point to); Claude Code reads it through the single `@AGENTS.md` import line in `CLAUDE.md` (Claude Code has no native AGENTS.md support as of mid-2026, so the import is the documented workaround); Gemini CLI reads it directly too, via `context.fileName` in `.gemini/settings.json` — `GEMINI.md` (both the root copy and `.gemini/GEMINI.md`) predated this file, duplicated or contradicted it, and was deleted 2026-09-06 (see [ticket 04](.scratch/rules-workflows-memory-conflicts/issues/04-gemini-md-fate.md)).

If you're an agent reading this: this file **is** the constitution. See [ADR 0001](docs/adr/0001-single-canonical-rule-file.md) for why the project is shaped this way.

## Document hierarchy

Every doc in this repo is exactly one of four kinds — **Rule**, **Status**, **Wayfinding**, **Memory** — defined in [CONTEXT.md](CONTEXT.md). This file is Rule's single canonical home: a rule lives here, or in a file this document explicitly names as where its detail lives (e.g. `.agents/rules/rules-windows.md`, cited below). Anywhere else that states a rule is either stale or wrong — fix it to link back here instead of restating it.

## Where the project currently stands
Read `docs/CURRENT_STATUS.md` first — it carries the running session log, the measured numbers, and what is in flight. Append a session entry there when you finish a piece of work; it is the handover point between sessions. (Only the legacy `.agents/workflows/` files used to reference it, so it was going unread.)

## Project Overview
AI-powered Thai product taxonomy management + similarity/dedup matching.
- **Backend:** Python + FastAPI (embedding provider, 384-dim)
- **Frontend:** Next.js + Supabase (Edge Functions + pgvector), Tailwind CSS
- **Algorithm:** Hybrid classification — LogReg head 85% + cleaned keyword/synonym 15% (L1 centroid fallback for unseen categories). Measured top-1 sub-category accuracy: **89.2%** (`531/595`) on the held-out test set (2026-12-09; top-3 **94.5%**, main-category **91.9%**), up from 82.2% (2026-11-30), 72.3% (2026-08-26) and 25.5% initial baseline. Lift comes from pruned `keyword_rules` (`match_type='mined_legacy'`, `scripts/mine_keywords_from_legacy.py`, `scripts/prune_toxic_keyword_rules.py`) + fine-tuned 384-dim `model_cache/minilm-thai-products-v1` (via `EMBEDDING_MODEL_PATH`) + `model_cache/category_logreg.joblib` (`scripts/train_category_classifier.py`)

## Project Constitution (กฎเหล็ก)
1. **`src/` structure only** — core code lives under `src/`
2. **Supabase is the single source of truth** — no SQLite / `human_feedback.db` dependency
3. **384-dim embeddings only** — `paraphrase-multilingual-MiniLM-L12-v2` (or fine-tuned 384-dim checkpoints via `EMBEDDING_MODEL_PATH`), column type `vector(384)`
4. **No Tailwind outside `taxonomy-app/`**
5. **Test before changing code or DB** — run pytest/jest first, never skip
6. **Never regress the measured accuracy baseline** — run `tests/integration/test_classification_accuracy.py` before and after any algorithm change. The old "≥72% F1" rule cited `tests/benchmark_similarity.py`, which printed a hardcoded "72%" without classifying anything; it was deleted 2026-08-26 and replaced by that real test. Raise the baselines in the test when an improvement is proven
7. **Connect via `127.0.0.1`, never `localhost`, in Python/FastAPI on Win32** — server binding accepts `127.0.0.1` or `0.0.0.0` (for LAN access); client/internal connections must always use `127.0.0.1` (never `localhost`). See Windows rules below
8. **Payload types come from the generated pillars** — table and API-payload types live only in `taxonomy-app/types/`. Domain types there (`Product`, `TaxonomyNode`, …) may add relations to the generated `*Row` types but must cover every column with a compatible type — `__tests__/rules/type-drift.test.ts` fails `tsc` when they drift. After changing a migration or a Pydantic model, run `npm run gen:types` in `taxonomy-app/` (needs the DB and FastAPI up) and commit the output in the same change. Why: [ADR 0004](docs/adr/0004-two-pillar-single-source-of-truth-types.md)
9. **Every API route obeys the API Contract below** — validated input, no silent success, gated service-role reads, consistent envelopes, a caller, a test, and its docs updated in the same change

## Known Unresolved Issues (re-verified 2026-08-26)
Original audit: `docs/reports/REPO_AUDIT_2026-08-19.md`. Current status:
1. ~~Edge Function `exec-sql` unauthenticated~~ — **fixed**: function removed, `verify_jwt` lines commented out, migration `20260822000003_drop_exec_sql_function.sql`
2. ~~No `middleware.ts`~~ — **fixed**: `taxonomy-app/middleware.ts` gates every non-GET `/api/*` behind a session cookie
3. ~~`taxonomy-app/jest.config.js` key misspelled `moduleNameMapping`~~ — **fixed**: line 39 now reads `moduleNameMapper`, `@/...` aliases resolve in tests
4. ~~`requirements.txt` lists `sqlite3`~~ — **fixed**
5. ~~Whole database readable from the internet without unlocking~~ — **fixed (2026-12-07)** ([F-001](.scratch/api-payload-docs-review/findings.md)): `middleware.ts` gates **every** `/api/*` request (GET and non-GET, including `/api/supabase/*` and `/api/fastapi/*`) behind the session cookie, except `/api/unlock` and `/api/lock`; `internal-auth.ts` enforces `INTERNAL_API_SECRET` ≥ 16 chars (no dev fallback) and `unlock` sets `secure` on HTTPS.

## Legacy Data
The 3,103 human-categorised products in `input/รายการสินค้าพร้อมหมวดหมู่_AI.txt` are ground truth: load them only via `src/utils/legacy_dataset.py`, and never mine keywords from its test split. The 4-script pipeline and the Recheck review flow live in `.agents/rules/rules-legacy-data.md`.

**Two gotchas that cost real debugging time:**
- FastAPI caches `keyword_rules` at startup. Adding rules to the DB changes nothing until the server reloads (it runs with `reload=True`, so touching a file under `src/` is enough).
- `INTERNAL_API_SECRET` must be set in `taxonomy-app/.env.local` or **every mutating API route returns 401** and the UI silently cannot save. It is not in any committed example file. After setting it, restart `npm run dev` — the Edge middleware reads env at server start, so an API route can see the value while the middleware still does not.

## MCP Tools Available in This Project
Configured in `.mcp.json` (ported from the old `.gemini/settings.json`, minus servers redundant with Claude Code's native tools):
- **postgres** — direct query access to the local Supabase Postgres DB (`127.0.0.1:54325`). Use for real DB inspection instead of guessing schema.
- **socraticode** — codebase impact/symbol/search tools (`codebase_impact`, `codebase_symbol`, `codebase_search`, `codebase_graph_circular`). Use before editing any shared function/module to see blast radius and callers.
- **sequential-thinking** — structured multi-step reasoning for complex logic (e.g. changes to the hybrid classification algorithm).
- **Google Colab (`colab-mcp`)** — user-scope MCP, not in `.mcp.json`: Antigravity `~/.gemini/config/mcp_config.json`, Claude Code `~/.claude.json` (added 2026-11-30), for GPU fine-tuning & batch OCR via Drive bridge `D:\ไดรฟ์ของฉัน\colab-check-products\`. Check Compute Units before GPU runs, keep `384-dim` & zero test-set leakage, and never commit `.ipynb`/datasets/weights — see [`.agents/rules/rules-google-colab.md`](.agents/rules/rules-google-colab.md).

Not ported: `filesystem` (redundant with Read/Edit/Write/Glob), `puppeteer` (redundant — this repo already has Playwright configured in `taxonomy-app/e2e/`), `domscribe` (unclear purpose, skipped). Also removed 2026-09-06: `memory`, a knowledge-graph MCP server — it wrote 0 bytes in the 2.5 weeks since it was added, fully redundant with Claude Code's own auto-memory which was already active. See [CONTEXT.md](CONTEXT.md) for how Memory (Personal vs Team) actually works in this repo.

## Blast-Radius Rule
Before editing any function, class, or shared module: check callers first. Use the `socraticode` MCP tools if available, otherwise `Grep`/`Glob` or the `Explore` agent for broader searches. Don't assume a change is isolated without checking.

## Windows / PowerShell
- Supabase API Gateway: port `54331` (`54321` is often Windows-reserved)
- Supabase DB port: `54325`
- FastAPI/Python: server binding accepts `127.0.0.1` or `0.0.0.0` (for LAN access); client connections must use `127.0.0.1`, not `localhost` (socket binding/resolution is unreliable on Win32)
- Frontend `.env.local`: use `http://localhost:3000` for the browser-facing URL (avoids CORS)
- PowerShell command chaining: use `;`, not `&&`

## LAN Access
`NEXT_PUBLIC_*` env vars are bundled into the browser, so `127.0.0.1` in them breaks other LAN machines. Use Next.js rewrites as a reverse proxy and relative paths (`/api/fastapi`, `/api/supabase`) for `NEXT_PUBLIC_*` values; keep absolute `127.0.0.1` URLs only in server-side env vars. Full checklist and firewall commands: `.agents/rules/rules-windows.md`.

## Authentication — there is none (verified 2026-08-30)

There is no login system in this project. Not "not finished" — never built. Verified four ways: zero `supabase.auth.*` calls anywhere in `app/`, `components/`, `utils/`; no login/signin/auth page (only `/unlock`); `auth.users` has **0 rows**; and exactly three files touch the session cookie (`middleware.ts`, `app/api/unlock/route.ts`, `utils/internal-auth.ts`).

`/unlock` is **one shared password for the whole office**, not a login. `computeSessionToken()` returns `sha256(INTERNAL_API_SECRET)`, so:
- the cookie value is identical for every person, every browser, every unlock, forever
- the 30-day `maxAge` is a browser-side convention only — the server keeps no record of issued cookies, so a copied token works indefinitely
- there is no per-person revocation; rotating `INTERNAL_API_SECRET` logs everyone out at once
- treat the cookie value as the password itself. This is why `taxonomy-app/e2e/.auth/` is gitignored
- `secure` flag is set automatically on HTTPS (`x-forwarded-proto === 'https'` or `https:`), plain HTTP on local LAN

**It is not office-LAN-only** (verified 2026-10-11). `START_TUNNEL.bat` runs a Cloudflare tunnel (`~/.cloudflared/config.yml`) that publishes `check.smilesboo.com` and `ckeck.smilesboo.com` → `localhost:3000`. Whenever it runs, treat the Next.js app as internet-facing: the shared `/unlock` password gates every `/api/*` route (including `/api/supabase/*` and `/api/fastapi/*` proxies). FastAPI `:8000` is *not* tunnelled, but it binds `0.0.0.0` with no gate, so any machine on the same network can call its write endpoints (`/api/v1/learn/verify`, `/learn/retrain`) directly — the owner accepted that LAN access as intentional on 2026-10-11 ([F-002](.scratch/api-payload-docs-review/findings.md)).

**Consequence for RLS: any policy that requires `auth.role()` to be `taxonomy_editor`/`taxonomy_admin`, or `auth.uid()` to match a column, can never be satisfied** — Supabase only ever issues `anon`/`authenticated`, and there is no user id. That was 42 of 56 policies when counted from `pg_policies` on 2026-08-30 (breakdown in `docs/CURRENT_STATUS.md` § Measurements moved from AGENTS.md); the four tables whose SELECT is locked that way (`audit_logs`, `imports`, `product_attributes`, `system_settings`) read back empty with the anon key.

So the security model is **one layer, not two**: `middleware.ts` gates every `/api/*` route (GET and non-GET, except `/api/unlock` and `/api/lock`), and everything that writes goes through `supabaseAdmin`, which bypasses RLS entirely. The `auth.*` policies are aspirational — written for a login system that does not exist. Do not treat them as a second line of defence, and do not "fix" a write path by adding a policy: nothing will satisfy it.

This also explains the whole class of silent failures chased through 2026-08-28…30: with the anon key an `UPDATE` returns HTTP 200 with `[]` and a `DELETE` returns 204 having deleted nothing. No error is raised, so the UI takes the success path and shows a false success toast.

Adding real auth (Supabase Auth + per-user identity) would make those 42 policies meaningful and give `review_history` a real reviewer, but it touches every route that currently uses the service role. It is a project, not a patch.

## Supabase / Database
- Use the Supabase client with TypeScript generics — no raw SQL in application code, no untyped queries
- RLS must be enabled on every table with an explicit policy — but read the Authentication section above first: a policy that references `auth.role()` or `auth.uid()` is unsatisfiable in this project, so it locks the table rather than protecting it. New writes belong in a service-role route behind `middleware.ts`, not behind a new policy
- Vector similarity: cosine distance (`<=>`)
- **Apply migrations only with `npx supabase migration up --local`** — never psycopg2, Studio or pasted SQL, which change the DB but leave `schema_migrations` blank. If one was applied another way, record it with `npx supabase migration repair --status applied <version> --local` in the same change. `tests/integration/test_migration_history.py` fails while any file is unrecorded
- **Before adding `NOT NULL`, grep every writer of that column** — a null can be a deliberate value (see "ไม่มีคำตอบ" in `CONTEXT.md`), and zero null rows today proves nothing about the next run
- See `.agents/rules/rules-supabase.md` for query examples

## API Contract
The rules every endpoint must meet — FastAPI (`src/api/routers/`) and Next.js (`taxonomy-app/app/api/`). Derived from the 2026-10-11 review ([map](.scratch/api-payload-docs-review/map.md), criteria in its `matrix.md`); the route-by-route reference is `docs/api/api-reference.md`.
- **Validate input before use** — Pydantic in FastAPI, zod (or a manual check covering every case) in Next.js. Bad input returns 4xx, never falls through to 500. An unchecked `await request.json()` or a free-form `dict` body is a violation
- **No silent success** — PostgREST answers `200 []` / `204` when an UPDATE or DELETE touched nothing (RLS, wrong id). Every write chains `.select('id')` and returns 404 when no row came back. A deliberate no-op (`status: "skipped"`) must be in the declared response type. Callers check `res.ok` / `success` before showing a success toast
- **Errors** — status codes: 400/422 bad input, 404 not found, 409 conflict, 5xx only for system faults. Shape is consistent within a layer: FastAPI `{detail}`, Next.js `{success: false, error}`. A 500 never carries `str(e)` — `logger.exception(...)` server-side and return a generic message
- **Envelope and casing** — Next.js returns `{success, data?, error?}` with any other key inside `data`; FastAPI returns its model unwrapped. Keys that cross a boundary are `snake_case`
- **Access** — every `/api/*` route (GET and non-GET, except `/api/unlock` and `/api/lock`) is gated by `middleware.ts` automatically. FastAPI has no gate of its own (see Authentication)
- **No dead routes** — every endpoint has at least one caller in the app, or a doc line saying it exists for scripts. Otherwise delete it
- **Tested** — at least one automated test hitting the endpoint directly, covering success and one failure (a mocked DB counts for writes)
- **Docs in the same change** — adding, removing or changing a route updates `docs/api/api-reference.md` (and `API_ARCHITECTURE.md` if the shape of the system changes) in the same commit

## Thai Text / Product Data
- Normalize Thai product text before comparing — never compare raw strings. Build cleaners only through the three factories in `fresh_implementations.py` (`create_standard_name_cleaner`, `create_import_name_cleaner`, `create_space_insensitive_cleaner`); both sides of a comparison use the same one. `tests/unit/test_cleaner_factories.py` fails on a hand-built `ThaiTextProcessor(...)`
- Naming: TypeScript `camelCase`, Python `snake_case`; no `any` in TypeScript
- See `.agents/rules/rules-thai-product.md` for examples

## Git Hygiene
- Never commit files >100MB, `model_cache/`, `node_modules/`, `.next/`, `.env*`, or credential files
- Run `git status` and `git diff --stat` before every commit/push
- Full checklist: `.agents/rules/rules-git-hygiene.md`

## UI Changes
This repo already has Playwright configured (`taxonomy-app/e2e/*.spec.ts`). After any UI change:
- Run the relevant spec, or `npx playwright test` for the full suite
- Check for horizontal scroll at 375px, console errors (`Failed to fetch`), and Thai text rendering (no clipped vowels, long text wrapped/truncated)
- Verify against the real local Supabase instance, not mocks

## Testing
- Python: `.venv/Scripts/python.exe -m pytest` (repo's venv only — system Python lacks pytest). Full suite ~2 min.
- Frontend: `npx jest --ci` in `taxonomy-app/` (~90s); typecheck with `npx tsc --noEmit`
- pytest needs FastAPI live on `:8000`, or its integration tests fail. jest's `__tests__/integration/*` and `__tests__/setup/database-setup.ts` fail at import because jest doesn't load `.env.local` — known, not caused by your change. Current pass/fail counts are Status: `docs/CURRENT_STATUS.md` § Measurements moved from AGENTS.md
- **`taxonomy-app/__tests__/rules/` is the mechanical half of this file** — it fails when a table type is declared outside `types/` (rule 8), when a domain type drifts from its generated `*Row` (rule 8, caught by `tsc`), when `middleware.ts` stops gating `/api/*`, or when this file outgrows 22,000 bytes (Antigravity silently truncates rule files past 24,000). Fix the code or the rule — never loosen these tests to get a change through
- Playwright: `npx playwright test` in `taxonomy-app/` (chromium, `workers: 1`). Current specs: `synonym-management.spec.ts`, `recheck-legacy.spec.ts`, `dedup-scan.spec.ts`, `import-to-pos.spec.ts`, `taxonomy-tree.spec.ts`, `accessibility.spec.ts` (4 stale specs deleted 2026-12-07).
- **e2e writes to the real database.** `playwright.setup.ts` unlocks a session once (without it `middleware.ts` 401s every non-GET), and any spec that saves or deletes must create its own rows and clean them up — never mutate whatever row happens to be first
- The suite runs serially on purpose: it shares one database, and the dev server compiles pages on first request, so a click can land before React hydrates and vanish with no error

## Key Directories
| Path | Purpose |
|------|---------|
| `src/api` | Python API (`api_server.py`, `routers/`) |
| `src/core` | Core AI logic (`fresh_implementations.py`, `models.py`) |
| `src/services` | Service layer (`ml_feedback_learning.py`) |
| `scripts` | CLI data-management scripts |
| `taxonomy-app` | Next.js app, UI, Supabase client |
| `docs` | Architecture, API docs, DB schema, reports |
| `taxonomy-app/supabase` | Edge Functions, migrations |
| `tests` | Pytest unit/integration tests |
| `.agents` | `rules/` and `skills/` read live by Antigravity IDE; `workflows/` is reference-only (GEMINI CLI predecessor, deprecated by Antigravity itself in favor of skills) |

## Reference: Original Agent Config
- `.agents/rules/` — rules-ai-agent (`always_on`), rules-supabase, rules-thai-product, rules-git-hygiene, rules-windows, rules-antigravity, rules-legacy-data, rules-google-colab (all `model_decision`). Antigravity loads them by the `trigger:` frontmatter field; Claude Code only reads them through links from this file. Each opens by naming the section of this file it details — this file wins any conflict
- `.agents/skills/` — 15 skills, read live by Antigravity IDE, and the only copy committed to git for 11 of them. Those 11 are marketplace skills installed via `npx skills add` (tracked in `skills-lock.json`), symlinked from `.claude/skills/` for Claude Code — `.agents/skills/` is the real files. The symlinks aren't committed (`.gitignore`'d): this checkout has `core.symlinks=false`, so `git add` would store a dereferenced copy instead of a symlink, silently reintroducing the duplication this section used to have — run `npx skills update` after cloning to (re)materialize them. The other 4 skills are project-specific and hand-written: `thai-taxonomy-expert`, `data-cleaner`, `pgvector-semantic-search`, `vercel-react-best-practices` — plain-copied (not symlinked, both copies committed) into `.claude/skills/` too so Claude Code can use them; edit both copies if you change one (see [ticket 06](.scratch/rules-workflows-memory-conflicts/issues/06-duplicate-skills.md))
- `.agents/workflows/` — smart_impact_workflow, workflow-new-feature, workflow-analyze-db, workflow-antigravity-verification
- `.agents/memory/` — logged bugs/lessons (bug_numpy_feature_names, dedup_refactor_lessons)
