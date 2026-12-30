-- Infosight AI — Phase 2 Migration: Google Sheets + Safe Two-Way Autonomy
-- Safe to run multiple times in Supabase Dashboard -> SQL Editor -> Run.

ALTER TABLE candidates
    ADD COLUMN IF NOT EXISTS source_type TEXT NOT NULL DEFAULT 'drive_cv',
    ADD COLUMN IF NOT EXISTS sheet_row_index INTEGER;

ALTER TABLE shortlists
    ADD COLUMN IF NOT EXISTS ai_reply_count INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS needs_human BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS followup_after TEXT;

CREATE TABLE IF NOT EXISTS conversation_turns (
    id BIGSERIAL PRIMARY KEY,
    shortlist_id BIGINT REFERENCES shortlists(id) ON DELETE CASCADE,
    req_id TEXT,
    candidate_id TEXT,
    direction TEXT NOT NULL,         -- 'inbound' or 'outbound'
    sender TEXT NOT NULL,            -- email or agent label
    body TEXT NOT NULL,
    reply_bucket TEXT,
    auto_generated BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conv_turns_shortlist ON conversation_turns(shortlist_id);
CREATE INDEX IF NOT EXISTS idx_conv_turns_candidate ON conversation_turns(candidate_id);

INSERT INTO system_flags (key, value, updated_at)
VALUES ('auto_reply_enabled', 'false', to_char(now() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"'))
ON CONFLICT (key) DO NOTHING;

GRANT USAGE ON SCHEMA public TO service_role;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO service_role;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO service_role;
