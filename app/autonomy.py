"""Phase 3 Autonomy Engine:
- (A) Autonomous Follow-Up & OOO Scheduler (with quiet hours & Urgent R1/R2 override)
- (C) Risk-Based Auto-Approve Lanes (GREEN / YELLOW / RED + daily cap)
- (D) RMG Digest Builder & Dispatcher (09:00 & 18:00 IST)
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from app.db import (
    get_bool_flag,
    get_dashboard_counts,
    get_system_flag,
    is_kill_switch_enabled,
    is_opted_out,
    list_all_shortlists_joined,
    list_requirements_with_counts,
    log_audit,
    log_conversation_turn,
    mark_message_processed,
    set_system_flag,
    update_shortlist,
    utc_now,
)
from app.mcp_tools import (
    render_email_template,
    send_gmail_message,
    upload_json_to_drive,
)

IST = timezone(timedelta(hours=5, minutes=30))


def now_ist() -> datetime:
    return datetime.now(IST)


def is_within_active_hours_ist(dt: datetime | None = None) -> bool:
    """Quiet-hours guardrail: only send scheduled follow-ups during active IST window."""
    cur = dt.astimezone(IST) if dt else now_ist()
    start_h = int(os.getenv("ACTIVE_HOURS_START_IST", "9"))
    end_h = int(os.getenv("ACTIVE_HOURS_END_IST", "20"))
    return start_h <= cur.hour < end_h


def _is_valid_email(email: str) -> bool:
    if not email:
        return False
    e = email.strip().lower()
    if e.startswith("unknown@") or "@" not in e or "." not in e.split("@")[-1]:
        return False
    return True


def classify_approval_lane(
    match_score: int,
    risk_flags: list[str],
    email_norm: str,
    opted_out: bool = False,
    last_reply_bucket: str | None = None,
    ai_reply_count: int = 0,
    max_ai_turns: int = 2,
    auto_approved_today: int = 0,
    daily_cap: int | None = None,
) -> dict[str, str]:
    """Classify a candidate into GREEN (auto-approve), YELLOW (human review), or RED (hard stop)."""
    cap = daily_cap if daily_cap is not None else int(os.getenv("AUTO_APPROVE_DAILY_CAP", "10"))
    green_threshold = int(os.getenv("GREEN_LANE_SCORE_THRESHOLD", "88"))

    if opted_out or last_reply_bucket in {"Unsubscribe/STOP", "Rate/Notice Question"} or ai_reply_count >= max_ai_turns:
        return {"lane": "RED", "reason": "Hard-stop boundary (opt-out, CTC/notice question, or turn cap)."}

    if match_score < 45:
        return {"lane": "RED", "reason": f"Score ({match_score}%) below minimum threshold."}

    if (
        match_score >= green_threshold
        and not risk_flags
        and _is_valid_email(email_norm)
        and auto_approved_today < cap
    ):
        return {"lane": "GREEN", "reason": f"Score {match_score}% >= {green_threshold}%, zero risk flags, valid email."}

    if match_score >= green_threshold and not risk_flags and auto_approved_today >= cap:
        return {"lane": "YELLOW", "reason": f"Daily Green-Lane auto-approve cap ({cap}/day) reached."}

    return {"lane": "YELLOW", "reason": "Requires human review (score 45–87% or risk flags present)."}


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _is_ooo_expired(followup_after: str | None, ref_utc: datetime) -> bool:
    if not followup_after:
        return False
    # Direct ISO check
    iso_dt = _parse_iso_dt(followup_after)
    if iso_dt:
        return ref_utc >= iso_dt
    # Friendly date string check (e.g. 'Jan 5, 2027' or '2027-01-05')
    for fmt in ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%d %b %Y"):
        try:
            d = datetime.strptime(followup_after.strip(), fmt).replace(tzinfo=timezone.utc)
            return ref_utc >= d
        except ValueError:
            continue
    return False


def run_followup_cycle(
    actor: str = "Follow-Up Scheduler",
    ignore_quiet_hours: bool = False,
    force_enable: bool = False,
    cooldown_days_override: float | None = None,
) -> dict[str, Any]:
    """Run one autonomous follow-up & OOO resume check across all active shortlist threads."""
    if is_kill_switch_enabled():
        return {"ran": False, "reason": "Kill-Switch is ON", "sent": 0, "skipped": 0, "items": []}

    if not force_enable and not get_bool_flag("followup_scheduler_enabled", False):
        return {"ran": False, "reason": "followup_scheduler_enabled is OFF", "sent": 0, "skipped": 0, "items": []}

    if not ignore_quiet_hours and not is_within_active_hours_ist():
        return {"ran": False, "reason": "Outside active IST hours (09:00-20:00)", "sent": 0, "skipped": 0, "items": []}

    cooldown_days = (
        cooldown_days_override
        if cooldown_days_override is not None
        else float(os.getenv("FOLLOWUP_COOLDOWN_DAYS", "3"))
    )
    now_utc = datetime.now(timezone.utc)
    rows = list_all_shortlists_joined()

    sent_items: list[dict[str, Any]] = []
    skipped = 0

    for item in rows:
        status = item.get("review_status") or ""
        if status not in {"INITIAL_SENT", "FOLLOWUP_1_SENT", "FOLLOWUP_2_SENT"}:
            continue
        if is_opted_out(item.get("email_norm", "")):
            skipped += 1
            continue
        if item.get("needs_human"):
            skipped += 1
            continue

        is_urgent = bool(item.get("is_urgent"))
        max_touches = 4 if is_urgent else 3  # Urgent R1/R2 unlocks 3rd follow-up (touch 4)
        touch_count = int(item.get("touch_count") or 0)
        if touch_count >= max_touches:
            skipped += 1
            continue

        # Check OOO pause date vs normal cooldown
        followup_after = item.get("followup_after")
        if item.get("last_reply_bucket") == "Out of Office" and followup_after:
            if not _is_ooo_expired(followup_after, now_utc):
                skipped += 1
                continue
        else:
            last_upd = _parse_iso_dt(item.get("updated_at"))
            if not last_upd or (now_utc - last_upd) < timedelta(days=cooldown_days):
                skipped += 1
                continue

        next_touch = touch_count + 1
        tpl_key = (
            "followup_1"
            if next_touch == 2
            else "followup_2"
            if next_touch == 3
            else "followup_3"
        )
        req_ctx = {
            "req_id": item["req_id"],
            "role_title": item.get("role_title", "Open Role"),
            "must_have_skills": item.get("must_have_skills", []),
            "location": item.get("req_location", "Bengaluru"),
            "work_mode": item.get("work_mode", "Hybrid"),
            "notice_ceiling": item.get("notice_ceiling", 30),
        }
        draft = render_email_template(tpl_key, item.get("name", ""), req_ctx)
        receipt = send_gmail_message(
            to_email=item["email_norm"],
            subject=draft["subject"],
            body=draft["body"],
            thread_id=item.get("last_thread_id"),
        )
        mark_message_processed(receipt["message_id"], receipt["thread_id"], direction="outbound")
        upload_json_to_drive(
            item["drive_logs_id"],
            f"{item['candidate_id']}_{tpl_key}_{receipt['message_id']}.json",
            {
                "req_id": item["req_id"],
                "candidate_id": item["candidate_id"],
                "template_key": tpl_key,
                "touch_number": next_touch,
                "urgent_override": is_urgent and next_touch == 4,
                "receipt": receipt,
            },
        )
        new_status = f"FOLLOWUP_{next_touch - 1}_SENT"
        update_shortlist(
            item["id"],
            {
                "review_status": new_status,
                "touch_count": next_touch,
                "last_thread_id": receipt["thread_id"],
                "followup_after": None,
                "updated_at": utc_now(),
            },
        )
        log_conversation_turn(
            shortlist_id=item["id"],
            req_id=item["req_id"],
            candidate_id=item["candidate_id"],
            direction="outbound",
            sender="Infosight Follow-Up Scheduler",
            body=draft["body"],
            auto_generated=True,
        )
        log_audit(
            actor=actor,
            action="AUTO_FOLLOWUP_SENT",
            details=(
                f"Sent {tpl_key} (touch {next_touch}/{max_touches}) to {item['email_norm']} "
                + ("(urgent R1/R2 override)." if (is_urgent and next_touch == 4) else ".")
            ),
            req_id=item["req_id"],
        )
        sent_items.append(
            {
                "shortlist_id": item["id"],
                "req_id": item["req_id"],
                "email": item["email_norm"],
                "template_key": tpl_key,
                "touch_count": next_touch,
            }
        )

    return {"ran": True, "sent": len(sent_items), "skipped": skipped, "items": sent_items}


def build_rmg_digest() -> dict[str, Any]:
    """Build an action-only RMG Digest highlighting items that need attention."""
    counts = get_dashboard_counts()
    reqs = list_requirements_with_counts()
    gap_reqs = [
        r for r in reqs
        if r.get("status") == "GAP_PENDING" or int(r.get("gap_count") or 0) > 0
    ]
    all_sls = list_all_shortlists_joined()

    interested = [
        {"req_id": s["req_id"], "name": s["name"], "email": s["email_norm"], "status": s["review_status"], "meeting_time": s.get("meeting_time")}
        for s in all_sls
        if s.get("last_reply_bucket") == "Interested" or s.get("review_status") == "INTERVIEW_SCHEDULED"
    ]
    human_queue = [
        {"req_id": s["req_id"], "name": s["name"], "email": s["email_norm"], "bucket": s.get("last_reply_bucket")}
        for s in all_sls
        if s.get("needs_human") or s.get("last_reply_bucket") == "Rate/Notice Question"
    ]

    ist_label = now_ist().strftime("%d %b %Y, %I:%M %p IST")
    lines = [
        f"Infosight RMG Digest — {ist_label}",
        "",
        f"Totals: {counts['requirements']} Reqs | {counts['candidates']} Candidates | {counts['contacted']} Contacted | {counts['replies']} Replies | {counts['opt_outs']} Opt-Outs",
        "",
        f"1. GAP_PENDING Roles ({len(gap_reqs)}):",
    ]
    for r in gap_reqs[:10]:
        lines.append(f"   - {r['req_id']}: {r['role_title']} ({r['matched_count']}/{r['target_count']} matched)")
    if not gap_reqs:
        lines.append("   - None")

    lines.append(f"\n2. Interested / Scheduled for Interview ({len(interested)}):")
    for c in interested[:10]:
        mt = f" — Slot: {c['meeting_time']}" if c.get("meeting_time") else ""
        lines.append(f"   - {c['name']} ({c['req_id']}, {c['status']}){mt}")
    if not interested:
        lines.append("   - None")

    lines.append(f"\n3. Waiting on Human Recruiter ({len(human_queue)}):")
    for c in human_queue[:10]:
        lines.append(f"   - {c['name']} ({c['req_id']}) — {c.get('bucket') or 'Turn cap / review'}")
    if not human_queue:
        lines.append("   - None")

    return {
        "generated_at_ist": ist_label,
        "subject": f"Infosight RMG Digest ({ist_label})",
        "text": "\n".join(lines),
        "counts": counts,
        "gap_pending_count": len(gap_reqs),
        "interested_count": len(interested),
        "human_queue_count": len(human_queue),
        "gap_reqs": gap_reqs[:10],
        "interested": interested[:10],
        "human_queue": human_queue[:10],
    }


def send_rmg_digest(recipient: str | None = None, actor: str = "RMG Digest Scheduler") -> dict[str, Any]:
    """Send the RMG Digest via Gmail and/or optional Google Chat Space webhook."""
    digest = build_rmg_digest()
    to_email = (recipient or os.getenv("DIGEST_RECIPIENT_EMAIL", "")).strip()
    chat_webhook = os.getenv("GOOGLE_CHAT_WEBHOOK_URL", "").strip()

    email_receipt = None
    if to_email and not is_kill_switch_enabled():
        email_receipt = send_gmail_message(
            to_email=to_email,
            subject=digest["subject"],
            body=digest["text"],
        )

    chat_sent = False
    if chat_webhook:
        try:
            r = httpx.post(chat_webhook, json={"text": digest["text"]}, timeout=10.0)
            chat_sent = r.status_code < 300
        except Exception as exc:
            print(f"[digest] Google Chat webhook failed: {exc}")

    slot_key = now_ist().strftime("%Y-%m-%d-%H")
    set_system_flag("last_digest_slot", slot_key)
    log_audit(
        actor=actor,
        action="RMG_DIGEST_SENT",
        details=(
            f"Digest generated (GAP={digest['gap_pending_count']}, "
            f"Interested={digest['interested_count']}, HumanQueue={digest['human_queue_count']}); "
            f"email={'sent' if email_receipt else 'preview-only'}, chat={'sent' if chat_sent else 'off'}."
        ),
    )
    return {"digest": digest, "email_receipt": email_receipt, "chat_sent": chat_sent}


def should_send_scheduled_digest(dt: datetime | None = None) -> bool:
    if not get_bool_flag("digest_enabled", False):
        return False
    cur = dt.astimezone(IST) if dt else now_ist()
    if cur.hour not in {9, 18} or cur.minute > 10:
        return False
    slot_key = cur.strftime("%Y-%m-%d-%H")
    return get_system_flag("last_digest_slot", "") != slot_key
