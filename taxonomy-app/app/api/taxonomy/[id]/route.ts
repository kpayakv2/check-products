import { NextRequest, NextResponse } from 'next/server'
import { z } from 'zod'
import { countCategoryBlockers, deleteRow, updateRow } from '@/utils/admin-db'
import { isStillReferenced, withErrorHandling } from '@/utils/error-handler'

const UUID_REGEX = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/
const ParamIdSchema = z.string().regex(UUID_REGEX, 'id ต้องเป็น UUID ที่ถูกต้อง')

const UpdateTaxonomySchema = z.object({
  name_th: z.string().min(1).optional(),
  name_en: z.string().nullable().optional(),
  description: z.string().nullable().optional(),
  parent_id: z.preprocess(
    (val) => (val === '' ? null : val),
    z.string().regex(UUID_REGEX, 'parent_id ต้องเป็น UUID').nullable().optional()
  ),
  keywords: z.array(z.string()).optional(),
  is_active: z.boolean().optional(),
  sort_order: z.number().optional(),
}).passthrough()

const isForeignKeyBlock = (error: unknown): boolean =>
  (error as { code?: string } | null)?.code === '23503' && isStillReferenced(error)

const BLOCKED_FALLBACK = 'ลบหมวดนี้ไม่ได้ เพราะยังมีข้อมูลอื่นอ้างถึงหมวดนี้หรือหมวดย่อยอยู่'

/**
 * Postgres บอกแค่ FK ตัวแรกที่ชน และชี้ไปที่หมวดย่อยตัวไหนก็ได้ที่ cascade ไปถึง
 * จึงนับเองทั้งต้นไม้ย่อยหลังจากถูกปฏิเสธแล้ว (ไม่ใช่เช็กก่อนลบ ซึ่งจะแข่งกับคนที่ย้ายสินค้าเข้ามาพอดี)
 * ถ้านับไม่ได้ก็ยังตอบ 409 ด้วยข้อความกลาง ๆ — การลบถูกปฏิเสธแน่นอนแล้ว
 */
async function blockedDeleteMessage(id: string): Promise<string> {
  try {
    const blockers = await countCategoryBlockers(id)
    const parts: string[] = []
    if (blockers.products > 0) {
      parts.push(`หมวดนี้ยังมีสินค้า ${blockers.products} รายการ (รวมหมวดย่อย) ย้ายสินค้าออกก่อนจึงจะลบได้`)
    }
    if (blockers.regex_rules > 0) {
      parts.push(`หมวดนี้ยังมีกฎ regex ${blockers.regex_rules} ข้อผูกอยู่ (รวมหมวดย่อย) ให้ผู้ดูแลระบบย้ายหรือลบกฎออกก่อนจึงจะลบได้`)
    }
    if (blockers.review_history > 0) {
      parts.push(`หมวดนี้ยังถูกอ้างถึงในประวัติการตรวจสินค้า ${blockers.review_history} รายการ (รวมหมวดย่อย) จึงลบไม่ได้ ติดต่อผู้ดูแลระบบ`)
    }
    return parts.length > 0 ? parts.join(' · ') : BLOCKED_FALLBACK
  } catch (error) {
    console.error('Counting category blockers failed', error)
    return BLOCKED_FALLBACK
  }
}

/**
 * PUT/DELETE /api/taxonomy/[id]
 *
 * เขียนผ่าน service role เพราะ policy ของ `taxonomy_nodes` ให้เฉพาะ
 * taxonomy_editor/admin แก้ได้ ส่วน anon จะได้ "สำเร็จ" แบบไม่มีอะไรเปลี่ยน
 * และตอบ 404 เมื่อไม่มีแถวถูกแก้/ถูกลบจริง แทนที่จะรายงานว่าสำเร็จเปล่า ๆ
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

    const bodyValidation = UpdateTaxonomySchema.safeParse(body)
    if (!bodyValidation.success) {
      return NextResponse.json(
        { success: false, error: 'ข้อมูลไม่ถูกต้อง', details: bodyValidation.error.issues },
        { status: 400 }
      )
    }

    const category = await updateRow('taxonomy_nodes', params.id, {
      ...bodyValidation.data,
      updated_at: new Date().toISOString()
    })

    if (!category) {
      return NextResponse.json(
        { success: false, error: 'ไม่พบหมวดหมู่ที่ต้องการแก้ไข' },
        { status: 404 }
      )
    }

    return NextResponse.json({ success: true, data: category })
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

    let deleted: boolean
    try {
      deleted = await deleteRow('taxonomy_nodes', params.id)
    } catch (error) {
      if (!isForeignKeyBlock(error)) throw error
      return NextResponse.json(
        { success: false, error: await blockedDeleteMessage(params.id) },
        { status: 409 }
      )
    }

    if (!deleted) {
      return NextResponse.json(
        { success: false, error: 'ไม่พบหมวดหมู่ที่ต้องการลบ' },
        { status: 404 }
      )
    }

    return NextResponse.json({ success: true })
  })
}
