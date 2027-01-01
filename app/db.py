"""Dual-mode persistence layer for the Infosight RMG Agent POC.

- Uses **Supabase (PostgreSQL)** automatically when `SUPABASE_URL` and
  `SUPABASE_SERVICE_ROLE_KEY` (or `SUPABASE_KEY`) are configured.
- Falls back cleanly to local **SQLite** (`data/infosight_rmg.db`) otherwise.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent.parent

_JSON_FIELDS = (
    "must_have_skills",
    "parsed_json",
    "matched_skills",
    "missing_must_haves",
    "risk_flags",
)

_supabase_client: Any = None


def get_supabase_url() -> str:
    return os.getenv("SUPABASE_URL", "").strip()


def get_supabase_key() -> str:
    return (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.getenv("SUPABASE_KEY", "").strip()
    )


def is_supabase_configured() -> bool:
    return bool(get_supabase_url() and get_supabase_key())


def get_db_mode() -> str:
    return "supabase" if is_supabase_configured() else "sqlite"


def _get_sb():
    global _supabase_client
    if _supabase_client is None:
        from supabase import create_client

        _supabase_client = create_client(get_supabase_url(), get_supabase_key())
    return _supabase_client


def get_db_path() -> Path:
    raw = os.getenv("DB_PATH", "data/infosight_rmg.db")
    path = Path(raw)
    if not path.is_absolute():
        path = BASE_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(get_db_path()), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def serialize_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    data = dict(row)
    for field in _JSON_FIELDS:
        if field in data and isinstance(data[field], str):
            try:
                data[field] = json.loads(data[field])
            except json.JSONDecodeError:
                pass
    return data


def _dump_for_sqlite(val: Any) -> Any:
    if isinstance(val, (list, dict)):
        return json.dumps(val)
    return val


def init_db() -> None:
    if is_supabase_configured():
        sb = _get_sb()
        # Ensure kill_switch_enabled default flag exists (schema itself comes from supabase/schema.sql)
        try:
            existing = sb.table("system_flags").select("key").eq("key", "kill_switch_enabled").execute()
            if not existing.data:
                sb.table("system_flags").insert(
                    {"key": "kill_switch_enabled", "value": "false", "updated_at": utc_now()}
                ).execute()
        except Exception as exc:
            print(
                f"[db] Warning: could not verify Supabase system_flags (did you run supabase/schema.sql?): {exc}"
            )
        return

    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS requirements (
                req_id TEXT PRIMARY KEY,
                role_title TEXT NOT NULL,
                must_have_skills TEXT NOT NULL,
                location TEXT NOT NULL,
                work_mode TEXT NOT NULL DEFAULT 'Hybrid',
                notice_ceiling INTEGER NOT NULL DEFAULT 30,
                target_count INTEGER NOT NULL DEFAULT 5,
                status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
                pipeline_step INTEGER NOT NULL DEFAULT 3,
                is_urgent INTEGER NOT NULL DEFAULT 0,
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
                parsed_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS shortlists (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                req_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL,
                match_score INTEGER NOT NULL,
                matched_skills TEXT NOT NULL,
                missing_must_haves TEXT NOT NULL,
                evidence_notes TEXT NOT NULL DEFAULT '',
                risk_flags TEXT NOT NULL,
                tier TEXT NOT NULL DEFAULT 'Tier 2',
                review_status TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
                touch_count INTEGER NOT NULL DEFAULT 0,
                ai_reply_count INTEGER NOT NULL DEFAULT 0,
                needs_human INTEGER NOT NULL DEFAULT 0,
                followup_after TEXT,
                approval_lane TEXT NOT NULL DEFAULT 'YELLOW',
                meeting_link TEXT,
                meeting_time TEXT,
                last_thread_id TEXT,
                last_reply_bucket TEXT,
                last_reply_text TEXT,
                drive_cv_url TEXT,
                updated_at TEXT NOT NULL,
                UNIQUE(req_id, candidate_id),
                FOREIGN KEY (req_id) REFERENCES requirements(req_id) ON DELETE CASCADE,
                FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS conversation_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                shortlist_id INTEGER,
                req_id TEXT,
                candidate_id TEXT,
                direction TEXT NOT NULL,
                sender TEXT NOT NULL,
                body TEXT NOT NULL,
                reply_bucket TEXT,
                auto_generated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS opt_outs (
                email_norm TEXT PRIMARY KEY,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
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
            """
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO system_flags (key, value, updated_at)
            VALUES ('kill_switch_enabled', 'false', ?)
            """,
            (utc_now(),),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO system_flags (key, value, updated_at)
            VALUES ('drive_sync_status', 'idle', ?)
            """,
            (utc_now(),),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO system_flags (key, value, updated_at)
            VALUES ('drive_sync_last_synced_at', '', ?)
            """,
            (utc_now(),),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO system_flags (key, value, updated_at)
            VALUES ('auto_reply_enabled', 'false', ?)
            """,
            (utc_now(),),
        )
        # Lightweight migration for existing local SQLite DBs
        for col_sql in (
            "ALTER TABLE requirements ADD COLUMN is_urgent INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE shortlists ADD COLUMN ai_reply_count INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE shortlists ADD COLUMN needs_human INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE shortlists ADD COLUMN followup_after TEXT",
            "ALTER TABLE shortlists ADD COLUMN approval_lane TEXT NOT NULL DEFAULT 'YELLOW'",
            "ALTER TABLE shortlists ADD COLUMN meeting_link TEXT",
            "ALTER TABLE shortlists ADD COLUMN meeting_time TEXT",
        ):
            try:
                conn.execute(col_sql)
            except sqlite3.OperationalError:
                pass
        for flag_key, flag_val in (
            ("auto_approve_enabled", "false"),
            ("followup_scheduler_enabled", "false"),
            ("auto_calendar_booking_enabled", "false"),
            ("digest_enabled", "false"),
            ("auto_relax_notice_enabled", "true"),
        ):
            conn.execute(
                "INSERT OR IGNORE INTO system_flags (key, value, updated_at) VALUES (?, ?, ?)",
                (flag_key, flag_val, utc_now()),
            )


# --- Audit logs ---


def log_audit(actor: str, action: str, details: str = "", req_id: str | None = None) -> None:
    payload = {
        "req_id": req_id,
        "actor": actor,
        "action": action,
        "details": details,
        "created_at": utc_now(),
    }
    if is_supabase_configured():
        _get_sb().table("audit_logs").insert(payload).execute()
        return

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO audit_logs (req_id, actor, action, details, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (req_id, actor, action, details, payload["created_at"]),
        )


def list_audit_logs(req_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    if is_supabase_configured():
        q = _get_sb().table("audit_logs").select("*").order("id", desc=True).limit(limit)
        if req_id:
            q = q.eq("req_id", req_id)
        return q.execute().data or []

    with get_conn() as conn:
        if req_id:
            rows = conn.execute(
                "SELECT * FROM audit_logs WHERE req_id = ? ORDER BY id DESC LIMIT ?",
                (req_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


# --- System flags ---


def get_system_flag(key: str, default: str = "false") -> str:
    if is_supabase_configured():
        res = _get_sb().table("system_flags").select("value").eq("key", key).limit(1).execute()
        if res.data:
            return str(res.data[0]["value"])
        return default

    with get_conn() as conn:
        row = conn.execute("SELECT value FROM system_flags WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default


def set_system_flag(key: str, value: str) -> None:
    now = utc_now()
    if is_supabase_configured():
        _get_sb().table("system_flags").upsert(
            {"key": key, "value": value, "updated_at": now}
        ).execute()
        return

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO system_flags (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, now),
        )


def is_kill_switch_enabled() -> bool:
    return get_system_flag("kill_switch_enabled", "false").lower() == "true"


def is_auto_reply_enabled() -> bool:
    return get_system_flag("auto_reply_enabled", "false").lower() == "true"


def set_auto_reply_enabled(enabled: bool) -> None:
    set_system_flag("auto_reply_enabled", "true" if enabled else "false")


def get_bool_flag(key: str, default: bool = False) -> bool:
    return get_system_flag(key, "true" if default else "false").lower() == "true"


def set_bool_flag(key: str, enabled: bool) -> None:
    set_system_flag(key, "true" if enabled else "false")


def list_all_shortlists_joined() -> list[dict[str, Any]]:
    """Fetch all shortlist rows joined with candidate & requirement fields (used by scheduler & digest)."""
    if is_supabase_configured():
        rows = (
            _get_sb()
            .table("shortlists")
            .select(
                "*, candidates(name, email_norm, phone_e164, cv_hash, source_filename, parsed_json), "
                "requirements(role_title, must_have_skills, location, work_mode, notice_ceiling, is_urgent, drive_logs_id, drive_cvs_id)"
            )
            .execute()
            .data
            or []
        )
        out: list[dict[str, Any]] = []
        for raw in rows:
            r = dict(raw)
            cand = r.pop("candidates", None) or {}
            req = r.pop("requirements", None) or {}
            if "location" in req:
                req["req_location"] = req.pop("location")
            out.append(serialize_row({**r, **cand, **req}))
        return out

    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                s.*, c.name, c.email_norm, c.phone_e164, c.cv_hash, c.source_filename, c.parsed_json,
                r.role_title, r.must_have_skills, r.location AS req_location,
                r.work_mode, r.notice_ceiling, r.is_urgent, r.drive_logs_id, r.drive_cvs_id
            FROM shortlists s
            JOIN candidates c ON c.candidate_id = s.candidate_id
            JOIN requirements r ON r.req_id = s.req_id
            ORDER BY s.id ASC
            """
        ).fetchall()
    return [serialize_row(r) for r in rows]


def log_conversation_turn(
    shortlist_id: int,
    req_id: str,
    candidate_id: str,
    direction: str,
    sender: str,
    body: str,
    reply_bucket: str | None = None,
    auto_generated: bool = False,
) -> None:
    payload = {
        "shortlist_id": shortlist_id,
        "req_id": req_id,
        "candidate_id": candidate_id,
        "direction": direction,
        "sender": sender,
        "body": body,
        "reply_bucket": reply_bucket,
        "auto_generated": bool(auto_generated),
        "created_at": utc_now(),
    }
    if is_supabase_configured():
        try:
            _get_sb().table("conversation_turns").insert(payload).execute()
        except Exception as exc:
            print(f"[db] Warning: conversation_turns insert skipped (run schema_v2_sheets_autonomy.sql): {exc}")
        return

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO conversation_turns (
                shortlist_id, req_id, candidate_id, direction, sender,
                body, reply_bucket, auto_generated, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                shortlist_id,
                req_id,
                candidate_id,
                direction,
                sender,
                body,
                reply_bucket,
                1 if auto_generated else 0,
                payload["created_at"],
            ),
        )


def list_conversation_turns(
    shortlist_id: int | None = None,
    candidate_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if is_supabase_configured():
        try:
            q = _get_sb().table("conversation_turns").select("*").order("id", desc=False).limit(limit)
            if shortlist_id is not None:
                q = q.eq("shortlist_id", shortlist_id)
            if candidate_id is not None:
                q = q.eq("candidate_id", candidate_id)
            return q.execute().data or []
        except Exception as exc:
            print(f"[db] Warning: conversation_turns query skipped: {exc}")
            return []

    clauses = []
    params: list[Any] = []
    if shortlist_id is not None:
        clauses.append("shortlist_id = ?")
        params.append(shortlist_id)
    if candidate_id is not None:
        clauses.append("candidate_id = ?")
        params.append(candidate_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT * FROM conversation_turns {where} ORDER BY id ASC LIMIT ?",
            params,
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["auto_generated"] = bool(d.get("auto_generated"))
        out.append(d)
    return out


def set_drive_sync_status(
    status: str,
    last_synced_at: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Persist Drive CV library sync status inside system_flags."""
    set_system_flag("drive_sync_status", status)
    if last_synced_at is not None:
        set_system_flag("drive_sync_last_synced_at", last_synced_at)
    if error is not None:
        set_system_flag("drive_sync_error", error[:300])
    elif status in {"syncing", "synced"}:
        set_system_flag("drive_sync_error", "")
    return get_drive_sync_status()


def get_drive_sync_status() -> dict[str, Any]:
    """Read the latest Drive CV library sync metadata from system_flags."""
    status = get_system_flag("drive_sync_status", "idle") or "idle"
    last_synced = get_system_flag("drive_sync_last_synced_at", "") or None
    err = get_system_flag("drive_sync_error", "") or None
    library_id = os.getenv("DRIVE_LIBRARY_ID", "").strip() or "local:00_Internal_CV_Library"
    result: dict[str, Any] = {
        "status": status,
        "last_synced_at": last_synced,
        "library_folder_id": library_id,
    }
    if err:
        result["error"] = err
    return result


# --- Opt-outs ---


def is_opted_out(email_norm: str) -> bool:
    clean = email_norm.strip().lower()
    if is_supabase_configured():
        res = _get_sb().table("opt_outs").select("email_norm").eq("email_norm", clean).limit(1).execute()
        return bool(res.data)

    with get_conn() as conn:
        row = conn.execute("SELECT 1 FROM opt_outs WHERE email_norm = ?", (clean,)).fetchone()
        return row is not None


def add_opt_out(email_norm: str, reason: str) -> None:
    clean = email_norm.strip().lower()
    now = utc_now()
    if is_supabase_configured():
        _get_sb().table("opt_outs").upsert(
            {"email_norm": clean, "reason": reason, "created_at": now}
        ).execute()
        return

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO opt_outs (email_norm, reason, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(email_norm) DO UPDATE SET reason = excluded.reason, created_at = excluded.created_at
            """,
            (clean, reason, now),
        )


# --- Processed Gmail messages ---


def is_message_processed(message_id: str) -> bool:
    if is_supabase_configured():
        res = (
            _get_sb()
            .table("processed_messages")
            .select("message_id")
            .eq("message_id", message_id)
            .limit(1)
            .execute()
        )
        return bool(res.data)

    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM processed_messages WHERE message_id = ?", (message_id,)
        ).fetchone()
        return row is not None


def mark_message_processed(
    message_id: str, thread_id: str | None = None, direction: str = "inbound"
) -> None:
    now = utc_now()
    if is_supabase_configured():
        _get_sb().table("processed_messages").upsert(
            {
                "message_id": message_id,
                "thread_id": thread_id,
                "direction": direction,
                "created_at": now,
            }
        ).execute()
        return

    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO processed_messages (message_id, thread_id, direction, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (message_id, thread_id, direction, now),
        )


def get_processed_message_ids() -> set[str]:
    if is_supabase_configured():
        res = _get_sb().table("processed_messages").select("message_id").execute()
        return {r["message_id"] for r in (res.data or [])}

    with get_conn() as conn:
        rows = conn.execute("SELECT message_id FROM processed_messages").fetchall()
        return {r["message_id"] for r in rows}


# --- Dashboard counts ---


def get_dashboard_counts() -> dict[str, int]:
    if is_supabase_configured():
        sb = _get_sb()
        reqs = sb.table("requirements").select("req_id", count="exact").execute().count or 0
        cands = sb.table("candidates").select("candidate_id", count="exact").execute().count or 0
        shortlisted = sb.table("shortlists").select("id", count="exact").execute().count or 0
        contacted = sb.table("shortlists").select("id", count="exact").gt("touch_count", 0).execute().count or 0
        replies = sb.table("shortlists").select("id", count="exact").eq("review_status", "REPLIED").execute().count or 0
        opt_outs = sb.table("opt_outs").select("email_norm", count="exact").execute().count or 0
        return {
            "requirements": reqs,
            "candidates": cands,
            "shortlisted": shortlisted,
            "contacted": contacted,
            "replies": replies,
            "opt_outs": opt_outs,
        }

    with get_conn() as conn:
        return {
            "requirements": conn.execute("SELECT COUNT(*) AS n FROM requirements").fetchone()["n"],
            "candidates": conn.execute("SELECT COUNT(*) AS n FROM candidates").fetchone()["n"],
            "shortlisted": conn.execute("SELECT COUNT(*) AS n FROM shortlists").fetchone()["n"],
            "contacted": conn.execute("SELECT COUNT(*) AS n FROM shortlists WHERE touch_count > 0").fetchone()["n"],
            "replies": conn.execute("SELECT COUNT(*) AS n FROM shortlists WHERE review_status = 'REPLIED'").fetchone()["n"],
            "opt_outs": conn.execute("SELECT COUNT(*) AS n FROM opt_outs").fetchone()["n"],
        }


# --- Requirements ---


def next_req_id() -> str:
    year = datetime.now(timezone.utc).year
    prefix = f"REQ-{year}-"
    if is_supabase_configured():
        res = (
            _get_sb()
            .table("requirements")
            .select("req_id")
            .like("req_id", f"{prefix}%")
            .execute()
        )
        req_ids = [r["req_id"] for r in (res.data or [])]
    else:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT req_id FROM requirements WHERE req_id LIKE ? ORDER BY req_id DESC",
                (f"{prefix}%",),
            ).fetchall()
            req_ids = [r["req_id"] for r in rows]

    max_num = 100
    for rid in req_ids:
        try:
            num = int(rid.split("-")[-1])
            if num > max_num:
                max_num = num
        except ValueError:
            continue
    return f"{prefix}{max_num + 1:04d}"


def insert_requirement(data: dict[str, Any]) -> dict[str, Any]:
    if is_supabase_configured():
        res = _get_sb().table("requirements").insert(data).execute()
        return serialize_row(res.data[0])

    cols = list(data.keys())
    vals = [_dump_for_sqlite(data[c]) for c in cols]
    placeholders = ", ".join("?" for _ in cols)
    with get_conn() as conn:
        conn.execute(
            f"INSERT INTO requirements ({', '.join(cols)}) VALUES ({placeholders})",
            vals,
        )
        row = conn.execute(
            "SELECT * FROM requirements WHERE req_id = ?", (data["req_id"],)
        ).fetchone()
    return serialize_row(row)


def get_requirement(req_id: str) -> dict[str, Any] | None:
    if is_supabase_configured():
        res = _get_sb().table("requirements").select("*").eq("req_id", req_id).limit(1).execute()
        return serialize_row(res.data[0]) if res.data else None

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM requirements WHERE req_id = ?", (req_id,)).fetchone()
    return serialize_row(row) if row else None


def update_requirement(req_id: str, fields: dict[str, Any]) -> None:
    if not fields:
        return
    if is_supabase_configured():
        _get_sb().table("requirements").update(fields).eq("req_id", req_id).execute()
        return

    assignments = ", ".join(f"{k} = ?" for k in fields.keys())
    vals = [_dump_for_sqlite(fields[k]) for k in fields.keys()] + [req_id]
    with get_conn() as conn:
        conn.execute(f"UPDATE requirements SET {assignments} WHERE req_id = ?", vals)


def bump_requirement_step(req_id: str, min_step: int, status: str | None = None) -> None:
    req = get_requirement(req_id)
    if not req:
        return
    updates: dict[str, Any] = {"pipeline_step": max(int(req.get("pipeline_step") or 1), min_step)}
    if status is not None:
        updates["status"] = status
    update_requirement(req_id, updates)


def list_requirements_with_counts() -> list[dict[str, Any]]:
    if is_supabase_configured():
        sb = _get_sb()
        reqs = (
            sb.table("requirements")
            .select("*")
            .order("created_at", desc=True)
            .order("req_id", desc=True)
            .execute()
            .data
            or []
        )
        sls = sb.table("shortlists").select("req_id, review_status, touch_count").execute().data or []
        by_req: dict[str, dict[str, int]] = {}
        for s in sls:
            bucket = by_req.setdefault(
                s["req_id"],
                {"matched_count": 0, "reply_count": 0, "opt_out_count": 0, "contacted_count": 0},
            )
            bucket["matched_count"] += 1
            if s.get("review_status") == "REPLIED":
                bucket["reply_count"] += 1
            if s.get("review_status") == "OPTED_OUT":
                bucket["opt_out_count"] += 1
            if (s.get("touch_count") or 0) > 0:
                bucket["contacted_count"] += 1
        result = []
        for r in reqs:
            item = serialize_row(r)
            item.update(
                by_req.get(
                    item["req_id"],
                    {"matched_count": 0, "reply_count": 0, "opt_out_count": 0, "contacted_count": 0},
                )
            )
            result.append(item)
        return result

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM requirements ORDER BY created_at DESC, req_id DESC"
        ).fetchall()
        result = []
        for row in rows:
            item = serialize_row(row)
            counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS matched_count,
                    SUM(CASE WHEN review_status = 'REPLIED' THEN 1 ELSE 0 END) AS reply_count,
                    SUM(CASE WHEN review_status = 'OPTED_OUT' THEN 1 ELSE 0 END) AS opt_out_count,
                    SUM(CASE WHEN touch_count > 0 THEN 1 ELSE 0 END) AS contacted_count
                FROM shortlists WHERE req_id = ?
                """,
                (item["req_id"],),
            ).fetchone()
            item["matched_count"] = counts["matched_count"] or 0
            item["reply_count"] = counts["reply_count"] or 0
            item["opt_out_count"] = counts["opt_out_count"] or 0
            item["contacted_count"] = counts["contacted_count"] or 0
            result.append(item)
    return result


# --- Candidates ---


def _next_candidate_id_from_list(cids: list[str]) -> str:
    max_num = 100
    for cid in cids:
        try:
            num = int(cid.split("-")[-1])
            if num > max_num:
                max_num = num
        except ValueError:
            continue
    return f"C-{max_num + 1}"


def get_candidate_by_hash(cv_hash: str) -> dict[str, Any] | None:
    if is_supabase_configured():
        res = _get_sb().table("candidates").select("*").eq("cv_hash", cv_hash).limit(1).execute()
        return serialize_row(res.data[0]) if res.data else None

    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM candidates WHERE cv_hash = ?", (cv_hash,)
        ).fetchone()
    return serialize_row(row) if row else None


def find_or_create_candidate(cv_hash: str, data: dict[str, Any]) -> str:
    if is_supabase_configured():
        sb = _get_sb()
        existing = sb.table("candidates").select("candidate_id").eq("cv_hash", cv_hash).limit(1).execute()
        if existing.data:
            return existing.data[0]["candidate_id"]
        all_ids = [r["candidate_id"] for r in (sb.table("candidates").select("candidate_id").execute().data or [])]
        candidate_id = _next_candidate_id_from_list(all_ids)
        sb.table("candidates").insert({"candidate_id": candidate_id, "cv_hash": cv_hash, **data}).execute()
        return candidate_id

    with get_conn() as conn:
        existing = conn.execute(
            "SELECT candidate_id FROM candidates WHERE cv_hash = ?", (cv_hash,)
        ).fetchone()
        if existing:
            return existing["candidate_id"]
        all_ids = [r["candidate_id"] for r in conn.execute("SELECT candidate_id FROM candidates").fetchall()]
        candidate_id = _next_candidate_id_from_list(all_ids)
        conn.execute(
            """
            INSERT INTO candidates (
                candidate_id, name, email_norm, phone_e164, cv_hash,
                source_file_id, source_filename, parsed_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                candidate_id,
                data["name"],
                data["email_norm"],
                data.get("phone_e164", ""),
                cv_hash,
                data.get("source_file_id"),
                data.get("source_filename"),
                _dump_for_sqlite(data["parsed_json"]),
                data["created_at"],
            ),
        )
        return candidate_id


def get_candidate(candidate_id: str) -> dict[str, Any] | None:
    if is_supabase_configured():
        res = _get_sb().table("candidates").select("*").eq("candidate_id", candidate_id).limit(1).execute()
        return serialize_row(res.data[0]) if res.data else None

    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)
        ).fetchone()
    return serialize_row(row) if row else None


def _derive_drive_cv_url(source_file_id: str | None, linked_url: str | None) -> str | None:
    if linked_url:
        return linked_url
    if not source_file_id:
        return None
    if source_file_id.startswith("local:"):
        return f"/local-drive/{source_file_id.removeprefix('local:')}"
    return f"https://drive.google.com/file/d/{source_file_id}/view"


def list_all_resumes(
    search: str | None = None,
    has_risk_flags: bool | None = None,
) -> list[dict[str, Any]]:
    """Fetch all unique processed candidates ordered by most recent parsed_at."""
    if is_supabase_configured():
        sb = _get_sb()
        cands = (
            sb.table("candidates")
            .select("*")
            .order("created_at", desc=True)
            .execute()
            .data
            or []
        )
        sls = (
            sb.table("shortlists")
            .select("candidate_id, drive_cv_url, updated_at")
            .order("updated_at", desc=True)
            .execute()
            .data
            or []
        )
        latest_cv_url: dict[str, str] = {}
        for s in sls:
            cid = s.get("candidate_id")
            if cid and s.get("drive_cv_url") and cid not in latest_cv_url:
                latest_cv_url[cid] = s["drive_cv_url"]
        raw_rows = [serialize_row(r) for r in cands]
    else:
        with get_conn() as conn:
            cands = conn.execute(
                "SELECT * FROM candidates ORDER BY created_at DESC, candidate_id DESC"
            ).fetchall()
            sls = conn.execute(
                "SELECT candidate_id, drive_cv_url FROM shortlists ORDER BY updated_at DESC"
            ).fetchall()
        latest_cv_url = {}
        for s in sls:
            cid = s["candidate_id"]
            if cid and s["drive_cv_url"] and cid not in latest_cv_url:
                latest_cv_url[cid] = s["drive_cv_url"]
        raw_rows = [serialize_row(r) for r in cands]

    search_q = search.strip().lower() if search and search.strip() else None
    results: list[dict[str, Any]] = []

    for r in raw_rows:
        parsed = r.get("parsed_json") if isinstance(r.get("parsed_json"), dict) else {}
        matched_skills = parsed.get("matched_skills") or []
        skills = list(dict.fromkeys(str(s) for s in matched_skills))
        risk_flags = list(parsed.get("risk_flags") or [])

        item = {
            "candidate_id": r["candidate_id"],
            "name": r["name"],
            "email": r["email_norm"],
            "phone": r.get("phone_e164") or parsed.get("phone") or "",
            "skills": skills,
            "experience_years": parsed.get("years_exp"),
            "notice_period_days": parsed.get("notice_days"),
            "location": parsed.get("location") or "Unknown",
            "file_name": r.get("source_filename") or "",
            "drive_cv_url": _derive_drive_cv_url(
                r.get("source_file_id"), latest_cv_url.get(r["candidate_id"])
            ),
            "cv_hash": r["cv_hash"],
            "risk_flags": risk_flags,
            "parsed_at": r["created_at"],
        }

        if has_risk_flags is True and not risk_flags:
            continue
        if has_risk_flags is False and risk_flags:
            continue
        if search_q:
            haystack = " ".join(
                [
                    item["name"],
                    item["email"],
                    item["location"],
                    item["file_name"],
                    " ".join(skills),
                ]
            ).lower()
            if search_q not in haystack:
                continue

        results.append(item)

    return results


# --- Shortlists ---


def upsert_shortlist(data: dict[str, Any]) -> int:
    if is_supabase_configured():
        res = (
            _get_sb()
            .table("shortlists")
            .upsert(data, on_conflict="req_id,candidate_id")
            .execute()
        )
        return int(res.data[0]["id"])

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT OR REPLACE INTO shortlists (
                req_id, candidate_id, match_score, matched_skills,
                missing_must_haves, evidence_notes, risk_flags, tier,
                review_status, drive_cv_url, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["req_id"],
                data["candidate_id"],
                int(data["match_score"]),
                _dump_for_sqlite(data["matched_skills"]),
                _dump_for_sqlite(data["missing_must_haves"]),
                data.get("evidence_notes", ""),
                _dump_for_sqlite(data["risk_flags"]),
                data.get("tier", "Tier 2"),
                data.get("review_status", "PENDING_APPROVAL"),
                data.get("drive_cv_url"),
                data["updated_at"],
            ),
        )
        return int(cur.lastrowid)


def get_shortlist_by_req(req_id: str) -> list[dict[str, Any]]:
    if is_supabase_configured():
        sb = _get_sb()
        rows = (
            sb.table("shortlists")
            .select("*, candidates(name, email_norm, phone_e164, cv_hash, source_filename, parsed_json)")
            .eq("req_id", req_id)
            .execute()
            .data
            or []
        )
        merged = []
        for r in rows:
            cand = r.pop("candidates", None) or {}
            item = serialize_row({**r, **cand})
            merged.append(item)
        merged.sort(key=lambda x: (0 if x.get("tier") == "Tier 1" else 1, -int(x.get("match_score") or 0)))
        return merged

    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                s.id, s.req_id, s.candidate_id, s.match_score, s.matched_skills,
                s.missing_must_haves, s.evidence_notes, s.risk_flags, s.tier,
                s.review_status, s.touch_count, s.ai_reply_count, s.needs_human, s.followup_after,
                s.approval_lane, s.meeting_link, s.meeting_time,
                s.last_thread_id, s.last_reply_bucket, s.last_reply_text, s.drive_cv_url, s.updated_at,
                c.name, c.email_norm, c.phone_e164, c.cv_hash, c.source_filename, c.parsed_json
            FROM shortlists s
            JOIN candidates c ON c.candidate_id = s.candidate_id
            WHERE s.req_id = ?
            ORDER BY CASE s.tier WHEN 'Tier 1' THEN 0 ELSE 1 END, s.match_score DESC
            """,
            (req_id,),
        ).fetchall()
    return [serialize_row(r) for r in rows]


def get_shortlist_joined(shortlist_id: int) -> dict[str, Any] | None:
    if is_supabase_configured():
        res = (
            _get_sb()
            .table("shortlists")
            .select(
                "*, candidates(name, email_norm, phone_e164, cv_hash, source_filename, parsed_json), "
                "requirements(role_title, must_have_skills, location, work_mode, notice_ceiling, drive_logs_id, drive_cvs_id)"
            )
            .eq("id", shortlist_id)
            .limit(1)
            .execute()
        )
        if not res.data:
            return None
        row = dict(res.data[0])
        cand = row.pop("candidates", None) or {}
        req = row.pop("requirements", None) or {}
        if "location" in req:
            req["req_location"] = req.pop("location")
        return serialize_row({**row, **cand, **req})

    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                s.id, s.req_id, s.candidate_id, s.match_score, s.matched_skills,
                s.missing_must_haves, s.evidence_notes, s.risk_flags, s.tier,
                s.review_status, s.touch_count, s.ai_reply_count, s.needs_human, s.followup_after,
                s.approval_lane, s.meeting_link, s.meeting_time,
                s.last_thread_id, s.last_reply_bucket, s.last_reply_text, s.drive_cv_url, s.updated_at,
                c.name, c.email_norm, c.phone_e164, c.cv_hash, c.source_filename, c.parsed_json,
                r.role_title, r.must_have_skills, r.location AS req_location,
                r.work_mode, r.notice_ceiling, r.is_urgent, r.drive_logs_id, r.drive_cvs_id
            FROM shortlists s
            JOIN candidates c ON c.candidate_id = s.candidate_id
            JOIN requirements r ON r.req_id = s.req_id
            WHERE s.id = ?
            """,
            (shortlist_id,),
        ).fetchone()
    return serialize_row(row) if row else None


def get_shortlist_status(req_id: str, candidate_id: str) -> dict[str, Any] | None:
    if is_supabase_configured():
        res = (
            _get_sb()
            .table("shortlists")
            .select("review_status, touch_count, last_reply_bucket")
            .eq("req_id", req_id)
            .eq("candidate_id", candidate_id)
            .limit(1)
            .execute()
        )
        return res.data[0] if res.data else None

    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT review_status, touch_count, last_reply_bucket
            FROM shortlists WHERE req_id = ? AND candidate_id = ?
            """,
            (req_id, candidate_id),
        ).fetchone()
    return dict(row) if row else None


def update_shortlist(shortlist_id: int, fields: dict[str, Any]) -> None:
    if not fields:
        return
    if is_supabase_configured():
        try:
            _get_sb().table("shortlists").update(fields).eq("id", shortlist_id).execute()
        except Exception as exc:
            # Graceful fallback if schema_v2_sheets_autonomy.sql hasn't been applied yet
            optional_v2 = {"ai_reply_count", "needs_human", "followup_after", "approval_lane", "meeting_link", "meeting_time"}
            core_fields = {k: v for k, v in fields.items() if k not in optional_v2}
            if core_fields and len(core_fields) < len(fields):
                print(f"[db] Warning: retrying update_shortlist without v2 columns: {exc}")
                _get_sb().table("shortlists").update(core_fields).eq("id", shortlist_id).execute()
            else:
                raise
        return

    assignments = ", ".join(f"{k} = ?" for k in fields.keys())
    vals = [_dump_for_sqlite(fields[k]) for k in fields.keys()] + [shortlist_id]
    with get_conn() as conn:
        conn.execute(f"UPDATE shortlists SET {assignments} WHERE id = ?", vals)


def get_active_gmail_threads() -> dict[str, int]:
    if is_supabase_configured():
        res = (
            _get_sb()
            .table("shortlists")
            .select("id, last_thread_id, review_status")
            .not_.is_("last_thread_id", "null")
            .execute()
        )
        out: dict[str, int] = {}
        for r in res.data or []:
            tid = r.get("last_thread_id") or ""
            if tid and not tid.startswith("sim-thr-") and r.get("review_status") not in {"REJECTED", "OPTED_OUT"}:
                out[tid] = int(r["id"])
        return out

    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, last_thread_id
            FROM shortlists
            WHERE last_thread_id IS NOT NULL
              AND last_thread_id != ''
              AND last_thread_id NOT LIKE 'sim-thr-%'
              AND review_status NOT IN ('REJECTED', 'OPTED_OUT')
            """
        ).fetchall()
    return {r["last_thread_id"]: int(r["id"]) for r in rows}
