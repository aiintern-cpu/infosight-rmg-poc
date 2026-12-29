-- Infosight AI — Recruiting & RMG Agent (Supabase / PostgreSQL Schema)
-- Run this once in: Supabase Dashboard -> SQL Editor -> New Query -> Run

CREATE TABLE IF NOT EXISTS requirements (
    req_id TEXT PRIMARY KEY,
    role_title TEXT NOT NULL,
    must_have_skills JSONB NOT NULL DEFAULT '[]'::jsonb,
    location TEXT NOT NULL,
    work_mode TEXT NOT NULL DEFAULT 'Hybrid',
    notice_ceiling INTEGER NOT NULL DEFAULT 30,
    target_count INTEGER NOT NULL DEFAULT 5,
    status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
    pipeline_step INTEGER NOT NULL DEFAULT 3,
    raw_jd TEXT NOT NULL DEFAULT '',
    drive_folder_id TEXT,
    drive_cvs_id TEXT,
    drive_profiles_id TEXT,
    drive_logs_id TEXT,
    drive_folder_url TEXT,
    drive_cvs_url TEXT,
    drive_profiles_url TEXT,
    drive_logs_url TEXT,
    gap_count INTEGER NOT NULL DEFAULT 0,
    duplicates_skipped INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email_norm TEXT NOT NULL,
    phone_e164 TEXT NOT NULL DEFAULT '',
    cv_hash TEXT NOT NULL UNIQUE,
    source_file_id TEXT,
    source_filename TEXT,
    parsed_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shortlists (
    id BIGSERIAL PRIMARY KEY,
    req_id TEXT NOT NULL REFERENCES requirements(req_id) ON DELETE CASCADE,
    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
    match_score INTEGER NOT NULL,
    matched_skills JSONB NOT NULL DEFAULT '[]'::jsonb,
    missing_must_haves JSONB NOT NULL DEFAULT '[]'::jsonb,
    evidence_notes TEXT NOT NULL DEFAULT '',
    risk_flags JSONB NOT NULL DEFAULT '[]'::jsonb,
    tier TEXT NOT NULL DEFAULT 'Tier 2',
    review_status TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
    touch_count INTEGER NOT NULL DEFAULT 0,
    last_thread_id TEXT,
    last_reply_bucket TEXT,
    last_reply_text TEXT,
    drive_cv_url TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(req_id, candidate_id)
);

CREATE TABLE IF NOT EXISTS opt_outs (
    email_norm TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id BIGSERIAL PRIMARY KEY,
    req_id TEXT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_flags (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processed_messages (
    message_id TEXT PRIMARY KEY,
    thread_id TEXT,
    direction TEXT NOT NULL DEFAULT 'inbound',
    created_at TEXT NOT NULL
);

INSERT INTO system_flags (key, value, updated_at)
VALUES ('kill_switch_enabled', 'false', to_char(now() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"'))
ON CONFLICT (key) DO NOTHING;

-- Helpful indexes for dashboard filters & Gmail polling
CREATE INDEX IF NOT EXISTS idx_shortlists_req_id ON shortlists(req_id);
CREATE INDEX IF NOT EXISTS idx_shortlists_thread_id ON shortlists(last_thread_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_req_id ON audit_logs(req_id);

-- Required grants for service_role (backend API key)
GRANT USAGE ON SCHEMA public TO service_role;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO service_role;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO service_role;
