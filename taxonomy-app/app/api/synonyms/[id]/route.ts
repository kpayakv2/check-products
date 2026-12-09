import { NextRequest, NextResponse } from 'next/server'
import { z } from 'zod'
import { deleteRow, insertRows, updateRow } from '@/utils/admin-db'
import { withErrorHandling } from '@/utils/error-handler'
import { notifyFastApiCacheReload } from '@/utils/fastapi-cache'
import { supabaseAdmin } from '@/utils/supabase-admin'

const UUID_REGEX = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/
const ParamIdSchema = z.string().regex(UUID_REGEX, 'id ต้องเป็น UUID ที่ถูกต้อง')

const UpdateSynonymTermSchema = z.object({
  term: z.string().min(1, 'คำพ้องต้องไม่ว่าง'),
  is_primary: z.boolean().optional(),
  confidence_score: z.number().min(0).max(1).optional(),
  source: z.string().optional(),
  language: z.string().optional(),
  is_verified: z.boolean().optional(),
})

const UpdateSynonymSchema = z.object({
  name_th: z.string().min(1).optional(),
  name: z.string().min(1).optional(),
  code: z.string().optional(),
  description: z.string().nullable().optional(),
  category_id: z.string().regex(UUID_REGEX, 'category_id ต้องเป็น UUID').nullable().optional(),
  is_active: z.boolean().optional(),
  terms: z.array(UpdateSynonymTermSchema).min(1, 'ต้องมีคำพ้องอย่างน้อย 1 คำ').optional(),
})

/**
 * PUT/DELETE /api/synonyms/[id]
 * เขียนผ่าน service role และตอบ 404 เมื่อไม่มีแถวถูกแตะจริง — ดูเหตุผลใน
 * `utils/admin-db.ts`
 */
export async function PUT(
  request: NextRequest,
  { params }: { params: { id: string } }
): Promise<NextResponse> {
  return withErrorHandling(async () => {
    const idValidation = ParamIdSchema.safeParse(params.id)
    if (!idValidation.success) {
      return NextResponse.json(
        { success: false, error: 'id ต้องเป็น UUID ที่ถูกต้อง' },
        { status: 400 }
      )
    }

    let body: unknown
    try {
      body = await request.json()
    } catch {
      return NextResponse.json(
        { success: false, error: 'Invalid JSON body' },
        { status: 400 }
      )
    }

    const bodyValidation = UpdateSynonymSchema.safeParse(body)
    if (!bodyValidation.success) {
      return NextResponse.json(
        { success: false, error: 'ข้อมูลไม่ถูกต้อง', details: bodyValidation.error.issues },
        { status: 400 }
      )
    }

    const { terms, name, ...rest } = bodyValidation.data
    const lemmaPatch = {
      ...rest,
      ...(name && !rest.name_th ? { name_th: name } : {}),
      updated_at: new Date().toISOString(),
    }

    const synonym = await updateRow<Record<string, unknown>>('synonym_lemmas', params.id, lemmaPatch)

    if (!synonym) {
      return NextResponse.json(
        { success: false, error: 'ไม่พบ synonym ที่ต้องการแก้ไข' },
        { status: 404 }
      )
    }

    let savedTerms: unknown[] | undefined
    if (terms) {
      const { error: deleteErr } = await supabaseAdmin
        .from('synonym_terms')
        .delete()
        .eq('lemma_id', params.id)
      if (deleteErr) throw deleteErr

      savedTerms = await insertRows('synonym_terms', terms.map((term) => ({
        lemma_id: params.id,
        term: term.term,
        is_primary: term.is_primary ?? false,
        confidence_score: term.confidence_score ?? 1,
        source: term.source ?? 'manual',
        language: term.language ?? 'th',
        is_verified: term.is_verified ?? (term.source ?? 'manual') === 'manual',
      })))
    }

    await notifyFastApiCacheReload()
    return NextResponse.json({
      success: true,
      data: savedTerms ? { ...synonym, terms: savedTerms } : synonym,
    })
  })
}

export async function DELETE(
  request: NextRequest,
  { params }: { params: { id: string } }
): Promise<NextResponse> {
  return withErrorHandling(async () => {
    const idValidation = ParamIdSchema.safeParse(params.id)
    if (!idValidation.success) {
      return NextResponse.json(
        { success: false, error: 'id ต้องเป็น UUID ที่ถูกต้อง' },
        { status: 400 }
      )
    }

    const deleted = await deleteRow('synonym_lemmas', params.id)

    if (!deleted) {
      return NextResponse.json(
        { success: false, error: 'ไม่พบ synonym ที่ต้องการลบ' },
        { status: 404 }
      )
    }

    await notifyFastApiCacheReload()
    return NextResponse.json({ success: true })
  })
}
