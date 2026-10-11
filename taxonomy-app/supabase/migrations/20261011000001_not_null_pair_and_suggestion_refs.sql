-- A pair without both products, or an attribute without a product, carries no meaning, yet these columns
-- allowed NULL — so the generated *Row types said "maybe null" while every caller assumed otherwise
-- (caught by __tests__/rules/type-drift.test.ts, 2026-10-11). Zero NULL rows existed when this was written
-- (similarity_matches 1,909, product_attributes 0). SET NOT NULL fails loudly if that has changed, and is a
-- no-op when re-run.
--
-- product_category_suggestions.suggested_category_id is deliberately left nullable:
-- scripts/recheck_legacy_categories.py records a row with no category when the classifier has no answer.
ALTER TABLE public.similarity_matches ALTER COLUMN product_a_id SET NOT NULL;
ALTER TABLE public.similarity_matches ALTER COLUMN product_b_id SET NOT NULL;
ALTER TABLE public.product_attributes ALTER COLUMN product_id SET NOT NULL;
ALTER TABLE public.product_attributes ALTER COLUMN attribute_type SET NOT NULL;
