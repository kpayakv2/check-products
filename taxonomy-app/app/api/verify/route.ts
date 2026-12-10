import { NextRequest, NextResponse } from 'next/server'
import { z } from 'zod'
import { supabaseAdmin } from '@/utils/supabase-admin'
import { readRowById, updateRow } from '@/utils/admin-db'
import { rateLimit } from '@/utils/rate-limit'
import { withErrorHandling } from '@/utils/error-handler'
import { validateRequest } from '@/utils/validation'

/**
 * POST /api/verify
 *
 * งานตรวจสองด่านในหน้า /data-quality → แท็บ Verify
 * เดิมหน้าเว็บเขียน `products` / `human_feedback` ตรงด้วย anon key ซึ่ง RLS ปิดอยู่
 * ผลคือ PATCH ได้ 200 พร้อม array ว่าง และ DELETE ได้ 204 ทั้งที่ไม่มีแถวไหนเปลี่ยน
 * ไม่มี error ให้จับ หน้าเว็บจึงรีเฟรชแล้วเจอรายการเดิมค้างอยู่ที่เดิม
 */

const OptionalProductFields = {
  price: z.coerce.number().min(0, 'ราคาต้องไม่ติดลบ').optional(),
  unit_name: z.string().trim().max(64).optional(),
  barcode: z.string().trim().max(64).optional(),
}

const SingleDecisionSchema = z.object({
  product_id: z.string().uuid('product_id ต้องเป็น UUID ที่ถูกต้อง'),
  // keep = ไม่ซ้ำ ส่งไปด่านตรวจหมวดหมู่ต่อ, discard = ซ้ำจริง ลบทิ้ง
  action: z.enum(['keep', 'discard', 'confirm_category']),
  category_id: z.string().uuid('category_id ต้องเป็น UUID ที่ถูกต้อง').optional(),
  ...OptionalProductFields,
})

const BatchConfirmSchema = z.object({
  action: z.literal('batch_confirm_category'),
  items: z
    .array(
      z.object({
        product_id: z.string().uuid('product_id ต้องเป็น UUID ที่ถูกต้อง'),
        category_id: z.string().uuid('category_id ต้องเป็น UUID ที่ถูกต้อง'),
        ...OptionalProductFields,
      })
    )
    .min(1, 'ต้องเลือกอย่างน้อย 1 รายการ')
    .max(100, 'อนุมัติได้ครั้งละไม่เกิน 100 รายการ'),
})

const DecisionSchema = z.union([BatchConfirmSchema, SingleDecisionSchema])

const limiter = rateLimit({
  interval: 60 * 1000,
  uniqueTokenPerInterval: 500,
})

interface ProductRow {
  id: string
  name_th: string
  category_id?: string | null
  status?: string
  metadata?: Record<string, unknown> | null
}

/**
 * บันทึกคำตัดสินของคนเป็นคู่ใน similarity_matches — ตารางเดียวที่ตัวเทรน ML ตรวจซ้ำอ่าน
 * (เดิมเขียน human_feedback ซึ่งไม่มีใครอ่าน คำตัดสินจากหน้านี้จึงไม่เคยถูกใช้สอน)
 *
 * คู่อีกฝั่งคือสินค้าในสตอกที่ขั้นนำเข้าจับคู่ไว้ (`metadata.matched_product_id`)
 * ถ้าไม่มี (แถวที่นำเข้าก่อนเก็บค่านี้) บันทึกไม่ได้ และต้องบอกผู้เรียกตรงๆ
 * เขียนไม่ผ่านไม่ทำให้คำตัดสินล้ม เพราะสถานะสินค้าบันทึกเป็นหลักแล้ว
 */
async function recordDedupPair(product: ProductRow, decision: 'duplicate' | 'different'): Promise<boolean> {
  const metadata = (product.metadata ?? {}) as Record<string, unknown>
  const stockId = typeof metadata.matched_product_id === 'string' ? metadata.matched_product_id : null
  if (!stockId) return false

  const { error } = await supabaseAdmin.from('similarity_matches').insert({
    product_a_id: product.id,
    product_b_id: stockId,
    similarity_score: Number(metadata.similarity_score ?? 0),
    match_type: 'import_review',
    algorithm: 'verify_page',
    is_duplicate: decision === 'duplicate',
    reviewed: true,
    reviewed_at: new Date().toISOString(),
    metadata: { product_a_name: product.name_th, labelled_by: 'verify_page' },
  })
  if (error) {
    console.error('บันทึกคู่ที่คนตัดสินไม่สำเร็จ:', error)
    return false
  }
  return true
}

/** สอนคีย์เวิร์ดจากหมวดที่คนยืนยัน — ไม่ให้ล้มทั้งคำขอถ้า FastAPI ไม่ว่าง */
async function learnFromDecision(productName: string, categoryId: string): Promise<boolean> {
  try {
    const fastapiUrl = process.env.FASTAPI_URL || 'http://127.0.0.1:8000'
    const response = await fetch(`${fastapiUrl}/api/v1/learn/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ product_name: productName, category_id: categoryId }),
    })
    return response.ok
  } catch (error) {
    console.error('Auto-learning failed (ไม่กระทบการบันทึก):', error)
    return false
  }
}

interface ConfirmCategoryParams {
  product_id: string
  category_id: string
  price?: number
  unit_name?: string
  barcode?: string
}

async function confirmSingleCategory(
  params: ConfirmCategoryParams
): Promise<{ ok: true; learned: boolean } | { ok: false; status: number; error: string }> {
  const { product_id, category_id, price, unit_name, barcode } = params
  const product = await readRowById<ProductRow>('products', product_id)
  if (!product) {
    return {
      ok: false,
      status: 404,
      error: 'ไม่พบสินค้ารายการนี้แล้ว (อาจถูกตัดสินไปก่อนหน้านี้)',
    }
  }

  const nowIso = new Date().toISOString()
  const patch: Record<string, unknown> = {
    category_id,
    status: 'approved',
    reviewed_at: nowIso,
    updated_at: nowIso,
  }
  if (price !== undefined) patch.price = price
  if (unit_name !== undefined) patch.unit_name = unit_name || null
  if (barcode !== undefined) patch.barcode = barcode || null

  const updated = await updateRow('products', product_id, patch)
  if (!updated) {
    return {
      ok: false,
      status: 404,
      error: 'บันทึกไม่สำเร็จ ไม่มีแถวไหนถูกแก้',
    }
  }

  // ประวัติการตรวจ — ไม่ให้ล้มทั้งคำขอถ้าเขียนประวัติไม่ผ่าน เพราะของหลักบันทึกไปแล้ว
  const { error: historyError } = await supabaseAdmin.from('review_history').insert({
    product_id,
    old_category_id: product.category_id ?? null,
    new_category_id: category_id,
    action: 'verify_category',
    comments: 'ยืนยันหมวดหมู่จากหน้า Data Quality → Verify',
  })
  if (historyError) {
    console.error('บันทึก review_history ไม่สำเร็จ:', historyError)
  }

  const learned = await learnFromDecision(product.name_th, category_id)
  return { ok: true, learned }
}

export async function POST(request: NextRequest): Promise<NextResponse> {
  return withErrorHandling(async () => {
    try {
      await limiter.check(120, 'verify-decision')
    } catch {
      return NextResponse.json(
        { success: false, error: 'ส่งคำขอถี่เกินไป กรุณารอสักครู่' },
        { status: 429 }
      )
    }

    const body = await validateRequest(request, DecisionSchema)
    if ('error' in body) {
      return NextResponse.json({ success: false, ...body }, { status: 400 })
    }

    if (body.action === 'batch_confirm_category') {
      const updatedIds: string[] = []
      const failedIds: string[] = []
      let learnedCount = 0

      for (const item of body.items) {
        const res = await confirmSingleCategory(item)
        if (res.ok) {
          updatedIds.push(item.product_id)
          if (res.learned) learnedCount += 1
        } else {
          failedIds.push(item.product_id)
        }
      }

      if (updatedIds.length === 0) {
        return NextResponse.json(
          { success: false, error: 'บันทึกไม่สำเร็จ ไม่มีแถวไหนถูกแก้', failed_ids: failedIds },
          { status: 404 }
        )
      }

      return NextResponse.json({
        success: true,
        data: {
          action: 'batch_confirm_category',
          updated_count: updatedIds.length,
          updated_ids: updatedIds,
          failed_ids: failedIds,
          learned_count: learnedCount,
        },
        action: 'batch_confirm_category',
        updated_count: updatedIds.length,
        updated_ids: updatedIds,
        failed_ids: failedIds,
        learned_count: learnedCount,
      })
    }

    const { product_id, action, category_id, price, unit_name, barcode } = body

    if (action === 'confirm_category' && !category_id) {
      return NextResponse.json(
        { success: false, error: 'ต้องเลือกหมวดหมู่ก่อนยืนยัน' },
        { status: 400 }
      )
    }

    if (action === 'confirm_category') {
      const res = await confirmSingleCategory({
        product_id,
        category_id: category_id as string,
        price,
        unit_name,
        barcode,
      })
      if (!res.ok) {
        return NextResponse.json({ success: false, error: res.error }, { status: res.status })
      }
      return NextResponse.json({
        success: true,
        data: {
          action,
          category_id,
          learned: res.learned,
        },
        action,
        category_id,
        learned: res.learned,
      })
    }

    const product = await readRowById<ProductRow>('products', product_id)
    if (!product) {
      return NextResponse.json(
        { success: false, error: 'ไม่พบสินค้ารายการนี้แล้ว (อาจถูกตัดสินไปก่อนหน้านี้)' },
        { status: 404 }
      )
    }

    // ทิ้งของซ้ำด้วยสถานะ rejected เหมือนที่ wizard ทำ — ถ้าลบแถว คู่ใน similarity_matches
    // จะหายตาม FK (ON DELETE CASCADE) และคำตัดสินนี้จะไม่ได้ใช้สอน ML
    if (action === 'discard') {
      const rejected = await updateRow('products', product_id, {
        status: 'rejected',
        updated_at: new Date().toISOString(),
      })
      if (!rejected) {
        return NextResponse.json(
          { success: false, error: 'บันทึกไม่สำเร็จ ไม่มีแถวไหนถูกแก้' },
          { status: 404 }
        )
      }
      const recorded = await recordDedupPair(product, 'duplicate')
      return NextResponse.json({ success: true, data: { action, feedback_recorded: recorded }, action })
    }

    const updated = await updateRow('products', product_id, {
      status: 'pending_review_category',
      updated_at: new Date().toISOString(),
    })
    if (!updated) {
      return NextResponse.json(
        { success: false, error: 'บันทึกไม่สำเร็จ ไม่มีแถวไหนถูกแก้' },
        { status: 404 }
      )
    }
    const recorded = await recordDedupPair(product, 'different')
    return NextResponse.json({ success: true, data: { action, feedback_recorded: recorded }, action })
  })
}
