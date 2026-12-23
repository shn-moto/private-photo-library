-- Mistral-Multimodal-Embed-1B vectors. The column is instant; build the index after the
-- archive is indexed: one build is far cheaper than 100k single inserts.
ALTER TABLE photo_index ADD COLUMN IF NOT EXISTS clip_embedding_mistral vector(1024);

-- after the reindex:
-- CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_clip_mistral_hnsw
--     ON photo_index USING hnsw (clip_embedding_mistral vector_cosine_ops)
--     WITH (m = 16, ef_construction = 128);
