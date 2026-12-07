import { NextRequest, NextResponse } from 'next/server'
import { z } from 'zod'
import { supabaseAdmin } from '@/utils/supabase-admin'
import { rateLimit } from '@/utils/rate-limit'
import { withErrorHandling } from '@/utils/error-handler'
import { validateRequest } from '@/utils/validation'
import type { SimilarityResolveInput } from '@/types'

const UUID_REGEX = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/

// Validation Schema
const ResolveDuplicateSchema = z.object({
  action: z.enum(['merge', 'keep_both']),
  id_a: z.string().regex(UUID_REGEX, 'id_a ต้องเป็น UUID ที่ถูกต้อง'),
  id_b: z.string().regex(UUID_REGEX, 'id_b ต้องเป็น UUID ที่ถูกต้อง'),
  keep_id: z.string().regex(UUID_REGEX, 'keep_id ต้องเป็น UUID ที่ถูกต้อง').optional(),
  similarity: z.coerce.number().min(0).max(1).default(1.0),
  ml_prediction: z.string().optional(),
  confidence: z.coerce.number().min(0).max(1).optional()
})

const limiter = rateLimit({
  interval: 60 * 1000, // 1 minute
  uniqueTokenPerInterval: 500, // Max 500 unique IPs per minute
})

/**
 * POST /api/similarity/resolve
 * จัดการสะสางสินค้าที่ซ้ำซ้อนภายในคลังสินค้า (Merge/Keep Both)
 * ตาม ADR 0003: คู่สินค้าไม่มีลำดับ ค้นหาแถวแบบสมมาตร อัปเดตแถวเดิมโดยไม่ทับ algorithm/match_type/similarity_score
 */
export async function POST(request: NextRequest): Promise<NextResponse> {
  return withErrorHandling(async () => {
    // Rate limiting
    try {
      await limiter.check(20, 'similarity-resolve') // 20 requests per minute per IP
    } catch {
      return NextResponse.json(
        { success: false, error: 'Too many requests' },
        { status: 429 }
      )
    }

    // Parse and validate request body
    const body = await validateRequest(request, ResolveDuplicateSchema)
    if ('error' in body) {
      return NextResponse.json(body, { status: 400 })
    }

    const { action, id_a, id_b, keep_id, similarity, ml_prediction, confidence } = body as SimilarityResolveInput & { similarity: number }

    console.info('Resolving duplicate pair', { action, id_a, id_b, keep_id })

    let remove_id: string | undefined
    let transferredBarcodes: string[] = []

    if (action === 'merge') {
      if (!keep_id) {
        return NextResponse.json(
          { success: false, error: 'keep_id is required for merge action' },
          { status: 400 }
        )
      }

      remove_id = keep_id === id_a ? id_b : id_a

      // Soft delete: Update the duplicate product status to 'duplicate' and read any barcodes to preserve
      const { data: updatedRows, error: updateError } = await supabaseAdmin
        .from('products')
        .update({ status: 'duplicate' })
        .eq('id', remove_id)
        .select('id, barcode, metadata')

      if (updateError) {
        console.error('Failed to update duplicate product status', updateError)
        return NextResponse.json(
          { success: false, error: 'Failed to update product status: ' + updateError.message },
          { status: 500 }
        )
      }

      if (!updatedRows || updatedRows.length === 0) {
        return NextResponse.json(
          { success: false, error: `ไม่พบสินค้าที่ต้องการลบ (ID: ${remove_id})` },
          { status: 404 }
        )
      }

      const removedRow = updatedRows[0] as {
        id: string
        barcode?: string | null
        metadata?: Record<string, unknown> | null
      }
      const removedMeta =
        removedRow.metadata && typeof removedRow.metadata === 'object' && !Array.isArray(removedRow.metadata)
          ? removedRow.metadata
          : null

      const removedBarcodes: string[] = []
      const seenRemoved = new Set<string>()
      const addRemovedBarcode = (val: unknown) => {
        if (typeof val !== 'string') return
        const trimmed = val.trim()
        if (!trimmed || seenRemoved.has(trimmed)) return
        seenRemoved.add(trimmed)
        removedBarcodes.push(trimmed)
      }
      addRemovedBarcode(removedRow.barcode)
      if (Array.isArray(removedMeta?.alt_barcodes)) {
        for (const alt of removedMeta.alt_barcodes) {
          addRemovedBarcode(alt)
        }
      }

      if (removedBarcodes.length > 0) {
        const { data: keptRows, error: keptSelectError } = await supabaseAdmin
          .from('products')
          .select('id, barcode, metadata')
          .eq('id', keep_id)
          .limit(1)

        if (keptSelectError) {
          console.error('Failed to query kept product for barcode transfer', keptSelectError)
        } else if (keptRows && keptRows.length > 0) {
          const keptRow = keptRows[0] as {
            id: string
            barcode?: string | null
            metadata?: Record<string, unknown> | null
          }
          const keptMeta =
            keptRow.metadata && typeof keptRow.metadata === 'object' && !Array.isArray(keptRow.metadata)
              ? { ...keptRow.metadata }
              : {}
          const primaryBarcode = typeof keptRow.barcode === 'string' ? keptRow.barcode.trim() : ''
          const existingAlts = Array.isArray(keptMeta.alt_barcodes)
            ? keptMeta.alt_barcodes
                .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
                .map((v) => v.trim())
            : []

          let nextPrimary: string | null = primaryBarcode || null
          let toMergeIntoAlt = [...removedBarcodes]
          if (!nextPrimary && toMergeIntoAlt.length > 0) {
            nextPrimary = toMergeIntoAlt[0]
            toMergeIntoAlt = toMergeIntoAlt.slice(1)
            transferredBarcodes.push(nextPrimary)
          }

          const nextAlts = [...existingAlts]
          const altSet = new Set(existingAlts)
          for (const bc of toMergeIntoAlt) {
            if (bc !== nextPrimary && !altSet.has(bc)) {
              altSet.add(bc)
              nextAlts.push(bc)
              transferredBarcodes.push(bc)
            }
          }

          if (transferredBarcodes.length > 0) {
            const keepUpdate: Record<string, unknown> = {}
            if (nextPrimary && nextPrimary !== (keptRow.barcode ?? null)) {
              keepUpdate.barcode = nextPrimary
            }
            if (nextAlts.length > existingAlts.length) {
              keepUpdate.metadata = { ...keptMeta, alt_barcodes: nextAlts }
            }
            if (Object.keys(keepUpdate).length > 0) {
              const { error: keepUpdateError } = await supabaseAdmin
                .from('products')
                .update(keepUpdate)
                .eq('id', keep_id)
                .select('id')
              if (keepUpdateError) {
                console.error('Failed to transfer barcodes to kept product', keepUpdateError)
              }
            }
          }
        }
      }
    }

    // 1. ค้นหาแถวเดิมแบบสมมาตร (ทั้ง (A,B) และ (B,A)) ตาม ADR 0003
    const { data: existingRows, error: searchError } = await supabaseAdmin
      .from('similarity_matches')
      .select('*')
      .or(`and(product_a_id.eq.${id_a},product_b_id.eq.${id_b}),and(product_a_id.eq.${id_b},product_b_id.eq.${id_a})`)
      .limit(1)

    if (searchError) {
      console.error('Failed to query existing similarity match', searchError)
      return NextResponse.json(
        { success: false, error: 'Failed to query existing similarity match: ' + searchError.message },
        { status: 500 }
      )
    }

    const existing = existingRows && existingRows.length > 0 ? existingRows[0] : null
    const nowIso = new Date().toISOString()

    if (existing) {
      // 2. พบแถวเดิม -> อัปเดตแถวนั้น (ไม่สร้างแถวใหม่ และไม่ทับ match_type/algorithm/similarity_score เดิม)
      const existingMeta = (existing.metadata && typeof existing.metadata === 'object' && !Array.isArray(existing.metadata))
        ? { ...existing.metadata }
        : {}

      // จัดการประวัติการตัดสินซ้ำ (Q9)
      const existingHistory = Array.isArray(existingMeta.history)
        ? [...existingMeta.history]
        : []

      if (existing.reviewed || existingMeta.resolved_action) {
        existingHistory.push({
          action: existingMeta.resolved_action || (existing.is_duplicate ? 'merge' : 'keep_both'),
          is_duplicate: existing.is_duplicate,
          reviewed_at: existing.reviewed_at || existingMeta.resolved_at || nowIso,
          keep_product_id: existingMeta.keep_product_id,
          removed_product_id: existingMeta.removed_product_id
        })
      }

      const updatedMetadata: Record<string, any> = {
        ...existingMeta,
        resolved_action: action,
        resolved_at: nowIso,
        live_similarity_score: similarity
      }

      if (action === 'merge') {
        updatedMetadata.keep_product_id = keep_id
        updatedMetadata.removed_product_id = remove_id
        if (transferredBarcodes.length > 0) {
          updatedMetadata.transferred_barcodes = transferredBarcodes
        }
      } else {
        delete updatedMetadata.keep_product_id
        delete updatedMetadata.removed_product_id
        delete updatedMetadata.transferred_barcodes
      }

      if (existingHistory.length > 0) {
        updatedMetadata.history = existingHistory
      }

      // บันทึกคำเดาของเครื่อง ณ ตอนตัดสิน (Q8)
      if (ml_prediction !== undefined) {
        updatedMetadata.ml_prediction = ml_prediction
      }
      if (confidence !== undefined) {
        updatedMetadata.ml_confidence = confidence
      }

      const { error: updateMatchError } = await supabaseAdmin
        .from('similarity_matches')
        .update({
          is_duplicate: action === 'merge',
          reviewed: true,
          reviewed_at: nowIso,
          metadata: updatedMetadata
        })
        .eq('id', existing.id)

      if (updateMatchError) {
        console.error('Failed to update similarity match record', updateMatchError)
        return NextResponse.json(
          { success: false, error: 'Failed to update similarity match: ' + updateMatchError.message },
          { status: 500 }
        )
      }
    } else {
      // 3. ไม่มีแถวเดิม -> insert แถวใหม่โดยเรียง ID (product_a_id < product_b_id)
      const [prod_a_id, prod_b_id] = [id_a, id_b].sort()
      const newMetadata: Record<string, any> = {
        resolved_action: action,
        resolved_at: nowIso
      }

      if (action === 'merge') {
        newMetadata.keep_product_id = keep_id
        newMetadata.removed_product_id = remove_id
        if (transferredBarcodes.length > 0) {
          newMetadata.transferred_barcodes = transferredBarcodes
        }
      }

      if (ml_prediction !== undefined) {
        newMetadata.ml_prediction = ml_prediction
      }
      if (confidence !== undefined) {
        newMetadata.ml_confidence = confidence
      }

      const { error: insertMatchError } = await supabaseAdmin
        .from('similarity_matches')
        .insert({
          product_a_id: prod_a_id,
          product_b_id: prod_b_id,
          similarity_score: similarity,
          match_type: 'semantic',
          algorithm: 'cosine',
          is_duplicate: action === 'merge',
          reviewed: true,
          reviewed_at: nowIso,
          metadata: newMetadata
        })

      if (insertMatchError) {
        console.error('Failed to insert similarity match record', insertMatchError)
        return NextResponse.json(
          { success: false, error: 'Failed to record match decision: ' + insertMatchError.message },
          { status: 500 }
        )
      }
    }

    if (action === 'merge') {
      return NextResponse.json({
        success: true,
        message: 'Products successfully merged. Duplicate product set to duplicate status.'
      })
    } else {
      return NextResponse.json({
        success: true,
        message: 'Decided to keep both products. Recorded exception in similarity matches.'
      })
    }
  }, 'POST /api/similarity/resolve')
}
