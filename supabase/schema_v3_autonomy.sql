-- Infosight AI — Phase 3 Migration: Full Autonomy Suite (A–E)
-- Safe to run multiple times in Supabase Dashboard -> SQL Editor -> Run.

ALTER TABLE requirements
    ADD COLUMN IF NOT EXISTS is_urgent BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE shortlists
    ADD COLUMN IF NOT EXISTS approval_lane TEXT NOT NULL DEFAULT 'YELLOW',
    ADD COLUMN IF NOT EXISTS meeting_link TEXT,
    ADD COLUMN IF NOT EXISTS meeting_time TEXT;

INSERT INTO system_flags (key, value, updated_at) VALUES
    ('auto_approve_enabled', 'false', to_char(now() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"')),
    ('followup_scheduler_enabled', 'false', to_char(now() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"')),
    ('auto_calendar_booking_enabled', 'false', to_char(now() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"')),
    ('digest_enabled', 'false', to_char(now() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"')),
    ('auto_relax_notice_enabled', 'true', to_char(now() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"'))
ON CONFLICT (key) DO NOTHING;

GRANT USAGE ON SCHEMA public TO service_role;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO service_role;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO service_role;
