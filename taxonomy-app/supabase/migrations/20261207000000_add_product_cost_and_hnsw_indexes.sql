-- Package 2: Add cost column on public.products and replace IVFFlat indexes with pgvector HNSW indexes

ALTER TABLE public.products ADD COLUMN IF NOT EXISTS cost NUMERIC;

DROP INDEX IF EXISTS public.products_embedding_idx;
CREATE INDEX products_embedding_idx
ON public.products
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

DROP INDEX IF EXISTS public.taxonomy_nodes_embedding_idx;
CREATE INDEX taxonomy_nodes_embedding_idx
ON public.taxonomy_nodes
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
