-- Migration: Add unordered unique index on similarity_matches
-- Reference: ADR 0003 (docs/adr/0003-unordered-product-pairs.md) and Ticket 03
--
-- ป้องกันการสร้างแถวซ้ำของคู่สินค้าเดียวกัน โดยไม่สนลำดับทิศทาง (A, B) หรือ (B, A)
-- แถวเดิมยังคงลำดับ id ที่เก็บไว้เดิม (เพื่อรักษาข้อมูลสินค้านำเข้าของ import_wizard_dedup)

CREATE UNIQUE INDEX IF NOT EXISTS idx_similarity_matches_unordered_pair
ON public.similarity_matches (
    LEAST(product_a_id, product_b_id),
    GREATEST(product_a_id, product_b_id)
);
