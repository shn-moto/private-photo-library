-- Migration: albums hidden from the lists (the album and its photos stay)
-- Run BEFORE deploying the code that reads the column:
--   docker exec -i smart_photo_db sh -c 'psql -U $POSTGRES_USER -d $POSTGRES_DB' < sql/migrate_add_album_hidden.sql

ALTER TABLE album ADD COLUMN IF NOT EXISTS is_hidden BOOLEAN NOT NULL DEFAULT FALSE;
