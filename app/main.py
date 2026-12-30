"""FastAPI backend for the Infosight AI Recruiting & RMG Agent POC."""

from __future__ import annotations

import asyncio
import base64
import html
import os
import secrets
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from app.agent import (  # noqa: E402
    classify_reply,
    is_gemini_configured,
    run_intake_pipeline,
)
from app.db import (  # noqa: E402
    BASE_DIR,
    add_opt_out,
    bump_requirement_step,
    find_or_create_candidate,
    get_active_gmail_threads,
    get_dashboard_counts,
    get_db_mode,
    get_drive_sync_status,
    get_processed_message_ids,
    get_requirement,
    get_shortlist_by_req,
    get_shortlist_joined,
    init_db,
    insert_requirement,
    is_kill_switch_enabled,
    list_all_resumes,
    list_audit_logs,
    list_requirements_with_counts,
    log_audit,
    mark_message_processed,
    next_req_id,
    set_drive_sync_status,
    set_system_flag,
    update_requirement,
    update_shortlist,
    upsert_shortlist,
    utc_now,
)
from app.mcp_tools import (  # noqa: E402
    check_guardrails,
    copy_cv_to_shortlist,
    ensure_local_library_seeded,
    fetch_thread_replies,
    get_local_drive_root,
    is_live_drive_configured,
    is_live_gmail_configured,
    list_and_download_cvs,
    provision_req_folders,
    render_email_template,
    send_gmail_message,
    upload_bytes_to_drive,
    upload_json_to_drive,
)

POLL_STATE: dict[str, str | int | None] = {
    "last_poll_at": None,
    "last_poll_summary": "Not polled yet",
    "processed_total": 0,
}


def _get_poll_interval() -> int:
    try:
        return max(0, int(os.getenv("GMAIL_POLL_INTERVAL_SECONDS", "120")))
    except ValueError:
        return 120


async def _gmail_poll_loop() -> None:
    while True:
        interval = _get_poll_interval()
        if interval <= 0:
            return
        await asyncio.sleep(interval)
        if not is_live_gmail_configured():
            continue
        try:
            await asyncio.to_thread(poll_gmail_replies_sync, "Auto Gmail Poller")
        except Exception as exc:
            POLL_STATE["last_poll_at"] = utc_now()
            POLL_STATE["last_poll_summary"] = f"Poll error: {exc}"
            print(f"[poller] Gmail poll error: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if not is_live_drive_configured():
        ensure_local_library_seeded()
    poll_task = None
    if _get_poll_interval() > 0:
        poll_task = asyncio.create_task(_gmail_poll_loop())
    try:
        yield
    finally:
        if poll_task:
            poll_task.cancel()
            with suppress(asyncio.CancelledError):
                await poll_task


app = FastAPI(
    title="Infosight AI — Recruiting & RMG Agent POC",
    version="0.2.0",
    lifespan=lifespan,
)

_allowed_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials="*" not in _allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def demo_basic_auth_middleware(request: Request, call_next):
    """Protect public deployments when DEMO_PASS is set (leaves localhost open when blank)."""
    demo_pass = os.getenv("DEMO_PASS", "")
    if not demo_pass or request.url.path == "/healthz" or request.method == "OPTIONS":
        return await call_next(request)

    demo_user = os.getenv("DEMO_USER", "infosight")
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Basic "):
        try:
            decoded = base64.b64decode(auth_header[6:]).decode("utf-8")
            user, password = decoded.split(":", 1)
            if secrets.compare_digest(user, demo_user) and secrets.compare_digest(
                password, demo_pass
            ):
                return await call_next(request)
        except Exception:
            pass

    return Response(
        content="Authentication required for Infosight RMG Agent demo.",
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="Infosight RMG Demo"'},
    )


STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount(
    "/local-drive",
    StaticFiles(directory=str(get_local_drive_root())),
    name="local-drive",
)


# --- Pydantic request schemas ---


class CreateReqBody(BaseModel):
    raw_jd: str = Field(min_length=10, description="Raw Job Description text")
    target_count: int = Field(default=5, ge=1, le=50)
    actor: str = "RMG Lead"


class ShortlistActionBody(BaseModel):
    action: Literal["Approve", "Hold", "Reject", "Source More"]
    actor: str = "RMG Lead"


class SendOutreachBody(BaseModel):
    shortlist_id: int
    template_key: Literal["initial", "followup_1", "followup_2"] | None = None
    subject: str | None = None
    body: str | None = None
    actor: str = "RMG Lead"


class ReplyBody(BaseModel):
    shortlist_id: int
    email_body: str = Field(min_length=1)
    actor: str = "Gmail Reply Webhook"


class KillSwitchBody(BaseModel):
    enabled: bool
    actor: str = "RMG Lead"


def _require_shortlist(shortlist_id: int) -> dict:
    item = get_shortlist_joined(shortlist_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Shortlist item {shortlist_id} not found.")
    return item


# --- Routes ---


@app.get("/healthz", include_in_schema=False)
def healthz():
    return {"ok": True, "db_mode": get_db_mode()}


@app.get("/", include_in_schema=False)
def serve_dashboard():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(str(index))


@app.get("/api/system/status")
def system_status():
    return {
        "kill_switch_enabled": is_kill_switch_enabled(),
        "db_mode": get_db_mode(),
        "drive_mode": "google_drive" if is_live_drive_configured() else "local_mirror",
        "gmail_mode": "gmail_api" if is_live_gmail_configured() else "simulated_gmail",
        "gemini_mode": "gemini_api" if is_gemini_configured() else "local_fallback",
        "poll_interval_seconds": _get_poll_interval(),
        "last_poll_at": POLL_STATE["last_poll_at"],
        "last_poll_summary": POLL_STATE["last_poll_summary"],
        "drive_sync": get_drive_sync_status(),
        "demo_auth_enabled": bool(os.getenv("DEMO_PASS", "")),
        "counts": get_dashboard_counts(),
    }


@app.get("/api/resumes")
def list_resumes(
    search: str | None = Query(default=None, description="Filter by name, skill, email, location, or file name"),
    has_risk_flags: bool | None = Query(default=None, description="Filter by presence of risk flags"),
):
    resumes = list_all_resumes(search=search, has_risk_flags=has_risk_flags)
    return {
        "total_resumes": len(resumes),
        "drive_sync": get_drive_sync_status(),
        "resumes": resumes,
    }


@app.get("/api/reqs")
def list_reqs():
    return {"requirements": list_requirements_with_counts()}


@app.post("/api/reqs")
def create_req(body: CreateReqBody):
    req_id = next_req_id()
    set_drive_sync_status("syncing")
    try:
        folders = provision_req_folders(req_id)
        pipeline_state = run_intake_pipeline(
            raw_jd=body.raw_jd,
            target_count=body.target_count,
            list_cvs_fn=list_and_download_cvs,
            existing_hashes=set(),
        )
    except Exception as exc:
        set_drive_sync_status("error", error=str(exc))
        raise
    jd = pipeline_state["jd_json"]
    scored = pipeline_state["scored_results"]
    duplicates_skipped = pipeline_state["duplicates_skipped"]
    gap_count = pipeline_state["gap_count"]
    status = pipeline_state["status"]

    now = utc_now()
    req_row = insert_requirement(
        {
            "req_id": req_id,
            "role_title": jd["role_title"],
            "must_have_skills": jd["must_have_skills"],
            "location": jd["location"],
            "work_mode": jd["work_mode"],
            "notice_ceiling": int(jd["notice_ceiling_days"]),
            "target_count": body.target_count,
            "status": status,
            "pipeline_step": 3,
            "raw_jd": body.raw_jd,
            "drive_folder_id": folders["req_folder_id"],
            "drive_cvs_id": folders["cvs_folder_id"],
            "drive_profiles_id": folders["profiles_folder_id"],
            "drive_logs_id": folders["logs_folder_id"],
            "drive_folder_url": folders["req_folder_url"],
            "drive_cvs_url": folders["cvs_folder_url"],
            "drive_profiles_url": folders["profiles_folder_url"],
            "drive_logs_url": folders["logs_folder_url"],
            "gap_count": gap_count,
            "duplicates_skipped": duplicates_skipped,
            "created_at": now,
        }
    )

    shortlist_ids: list[int] = []
    for entry in scored:
        file_info = entry["file"]
        parsed = entry["parsed"]
        tier = entry["tier"]
        cv_hash = file_info["cv_hash"]
        email_norm = str(parsed.get("email", "unknown@example.com")).strip().lower()

        candidate_id = find_or_create_candidate(
            cv_hash=cv_hash,
            data={
                "name": parsed["name"],
                "email_norm": email_norm,
                "phone_e164": parsed.get("phone", ""),
                "source_file_id": file_info["file_id"],
                "source_filename": file_info["filename"],
                "parsed_json": parsed,
                "created_at": now,
            },
        )

        copied_cv = copy_cv_to_shortlist(
            file_info["file_id"], folders["cvs_folder_id"], file_info["filename"]
        )
        upload_json_to_drive(
            folders["profiles_folder_id"],
            f"{candidate_id}_match_{parsed['match_score']}.json",
            {
                "req_id": req_id,
                "candidate_id": candidate_id,
                "cv_hash": cv_hash,
                "source_filename": file_info["filename"],
                "tier": tier,
                "parsed": parsed,
            },
        )

        sid = upsert_shortlist(
            {
                "req_id": req_id,
                "candidate_id": candidate_id,
                "match_score": int(parsed["match_score"]),
                "matched_skills": parsed["matched_skills"],
                "missing_must_haves": parsed["missing_must_haves"],
                "evidence_notes": parsed["evidence_notes"],
                "risk_flags": parsed["risk_flags"],
                "tier": tier,
                "review_status": "PENDING_APPROVAL",
                "drive_cv_url": copied_cv["url"],
                "updated_at": now,
            }
        )
        shortlist_ids.append(sid)

    log_audit(
        actor=body.actor,
        action="REQ_CREATED",
        details=(
            f"Provisioned Drive folders ({folders['mode']}). "
            f"Matched {len(shortlist_ids)}/{body.target_count} CVs; "
            f"duplicates skipped via cv_hash: {duplicates_skipped}; status={status}."
        ),
        req_id=req_id,
    )
    set_drive_sync_status("synced", last_synced_at=utc_now())

    return {
        "requirement": req_row,
        "folders": folders,
        "matched_count": len(shortlist_ids),
        "duplicates_skipped": duplicates_skipped,
        "gap_count": gap_count,
    }


@app.get("/api/reqs/{req_id}/shortlist")
def get_shortlist(req_id: str):
    req = get_requirement(req_id)
    if not req:
        raise HTTPException(status_code=404, detail=f"Requirement {req_id} not found.")
    return {
        "requirement": req,
        "shortlist": get_shortlist_by_req(req_id),
    }


@app.post("/api/shortlist/{shortlist_id}/action")
def shortlist_action(shortlist_id: int, body: ShortlistActionBody):
    item = _require_shortlist(shortlist_id)
    req_id = item["req_id"]

    status_map = {
        "Approve": "APPROVED",
        "Hold": "HOLD",
        "Reject": "REJECTED",
    }

    if body.action == "Source More":
        log_audit(
            actor=body.actor,
            action="SOURCE_MORE_REQUESTED",
            details=(
                f"Flagged {req_id} for external adapter expansion (LinkedIn/Naukri/Indeed "
                f"are mocked in this Drive POC). Triggered after reviewing {item['name']}."
            ),
            req_id=req_id,
        )
        update_requirement(req_id, {"status": "GAP_PENDING"})
        return {
            "shortlist_id": shortlist_id,
            "action": body.action,
            "message": "Logged SOURCE_MORE request (external job board adapters mocked in POC).",
        }

    new_status = status_map[body.action]
    update_shortlist(shortlist_id, {"review_status": new_status, "updated_at": utc_now()})
    if new_status == "APPROVED":
        bump_requirement_step(req_id, 4)

    log_audit(
        actor=body.actor,
        action=f"REVIEW_{new_status}",
        details=f"{body.action} applied to {item['name']} ({item['candidate_id']}).",
        req_id=req_id,
    )
    return {"shortlist_id": shortlist_id, "review_status": new_status}


@app.get("/api/outreach/preview/{shortlist_id}")
def preview_outreach(
    shortlist_id: int,
    template_key: Literal["initial", "followup_1", "followup_2"] | None = Query(default=None),
):
    item = _require_shortlist(shortlist_id)
    if template_key is None:
        if item["touch_count"] == 0:
            template_key = "initial"
        elif item["touch_count"] == 1:
            template_key = "followup_1"
        else:
            template_key = "followup_2"

    req_ctx = {
        "req_id": item["req_id"],
        "role_title": item["role_title"],
        "must_have_skills": item["must_have_skills"],
        "location": item["req_location"],
        "work_mode": item["work_mode"],
        "notice_ceiling": item["notice_ceiling"],
    }
    draft = render_email_template(template_key, item["name"], req_ctx)
    return {
        "shortlist_id": shortlist_id,
        "template_key": template_key,
        "to_email": item["email_norm"],
        **draft,
    }


@app.post("/api/outreach/send")
def send_outreach(body: SendOutreachBody):
    item = _require_shortlist(body.shortlist_id)
    req_id = item["req_id"]
    cand_id = item["candidate_id"]

    guard = check_guardrails(req_id, cand_id)
    if not guard["allowed"]:
        log_audit(
            actor=body.actor,
            action="OUTREACH_BLOCKED",
            details=f"Blocked send to {item['name']} ({item['email_norm']}): {guard['reason']}",
            req_id=req_id,
        )
        raise HTTPException(status_code=403, detail=guard["reason"])

    touch_num = int(item["touch_count"]) + 1
    template_key = body.template_key or (
        "initial" if touch_num == 1 else "followup_1" if touch_num == 2 else "followup_2"
    )
    req_ctx = {
        "req_id": req_id,
        "role_title": item["role_title"],
        "must_have_skills": item["must_have_skills"],
        "location": item["req_location"],
        "work_mode": item["work_mode"],
        "notice_ceiling": item["notice_ceiling"],
    }
    draft = render_email_template(template_key, item["name"], req_ctx)
    subject = body.subject.strip() if body.subject and body.subject.strip() else draft["subject"]
    email_body = body.body.strip() if body.body and body.body.strip() else draft["body"]

    receipt = send_gmail_message(
        to_email=item["email_norm"],
        subject=subject,
        body=email_body,
        thread_id=item["last_thread_id"],
    )
    mark_message_processed(receipt["message_id"], receipt["thread_id"], direction="outbound")
    receipt_filename = f"{cand_id}_touch{touch_num}_{receipt['message_id']}.json"
    receipt_doc = upload_json_to_drive(
        item["drive_logs_id"],
        receipt_filename,
        {
            "req_id": req_id,
            "candidate_id": cand_id,
            "template_key": template_key,
            "touch_number": touch_num,
            "receipt": receipt,
        },
    )

    new_status = "INITIAL_SENT" if touch_num == 1 else f"FOLLOWUP_{touch_num - 1}_SENT"
    update_shortlist(
        body.shortlist_id,
        {
            "review_status": new_status,
            "touch_count": touch_num,
            "last_thread_id": receipt["thread_id"],
            "updated_at": utc_now(),
        },
    )
    bump_requirement_step(req_id, 4, status="OUTREACH_ACTIVE")

    log_audit(
        actor=body.actor,
        action="OUTREACH_SENT",
        details=(
            f"Sent {template_key} (#{touch_num}) to {item['email_norm']} via {receipt['mode']}. "
            f"Receipt logged: {receipt_filename}."
        ),
        req_id=req_id,
    )
    return {
        "shortlist_id": body.shortlist_id,
        "review_status": new_status,
        "touch_count": touch_num,
        "receipt": receipt,
        "receipt_url": receipt_doc["url"],
    }


def _handle_inbound_reply(
    item: dict,
    email_body: str,
    actor: str,
    attachments: list[dict] | None = None,
    message_id: str | None = None,
) -> dict:
    req_id = item["req_id"]
    cand_id = item["candidate_id"]

    saved_attachments: list[str] = []
    for att in attachments or []:
        safe_name = f"{cand_id}_reply_{att['filename']}"
        uploaded = upload_bytes_to_drive(
            item["drive_cvs_id"],
            safe_name,
            att["data"],
            att.get("mime_type", "application/pdf"),
        )
        saved_attachments.append(uploaded["url"])

    classification = classify_reply(email_body)
    bucket = classification["bucket"]
    should_stop = bool(classification["should_stop"])
    should_opt_out = bool(classification["should_opt_out"])

    if should_opt_out:
        add_opt_out(item["email_norm"], f"Candidate replied: {email_body[:200]}")
        new_status = "OPTED_OUT"
    elif should_stop:
        new_status = "REPLIED"
    else:
        new_status = item["review_status"]

    reply_filename = f"{cand_id}_reply_{utc_now().replace(':', '')}.json"
    upload_json_to_drive(
        item["drive_logs_id"],
        reply_filename,
        {
            "req_id": req_id,
            "candidate_id": cand_id,
            "from": item["email_norm"],
            "gmail_message_id": message_id,
            "reply_body": email_body,
            "saved_attachments": saved_attachments,
            "classification": classification,
            "new_status": new_status,
            "received_at": utc_now(),
        },
    )

    update_shortlist(
        item["id"],
        {
            "review_status": new_status,
            "last_reply_bucket": bucket,
            "last_reply_text": email_body,
            "updated_at": utc_now(),
        },
    )
    bump_requirement_step(req_id, 5, status="REPLIES_ACTIVE")

    att_note = f" Saved {len(saved_attachments)} attachment(s) to 01_CVs/." if saved_attachments else ""
    log_audit(
        actor=actor,
        action="REPLY_CLASSIFIED",
        details=(
            f"From {item['name']} ({item['email_norm']}): bucket='{bucket}', "
            f"stop_on_reply={should_stop}, opt_out={should_opt_out}.{att_note}"
        ),
        req_id=req_id,
    )
    if message_id:
        mark_message_processed(message_id, item.get("last_thread_id"), direction="inbound")

    return {
        "shortlist_id": item["id"],
        "classification": classification,
        "review_status": new_status,
        "saved_attachments": saved_attachments,
    }


def poll_gmail_replies_sync(actor: str = "Manual Gmail Poll") -> dict:
    """Check Gmail API for new replies on active shortlist threads."""
    if not is_live_gmail_configured():
        summary = "Gmail not configured (local simulated mode)."
        POLL_STATE["last_poll_at"] = utc_now()
        POLL_STATE["last_poll_summary"] = summary
        return {"polled_threads": 0, "new_replies": 0, "results": [], "summary": summary}

    thread_to_sl = get_active_gmail_threads()
    if not thread_to_sl:
        summary = "No live Gmail threads to poll yet."
        POLL_STATE["last_poll_at"] = utc_now()
        POLL_STATE["last_poll_summary"] = summary
        return {"polled_threads": 0, "new_replies": 0, "results": [], "summary": summary}

    processed_ids = get_processed_message_ids()
    inbound = fetch_thread_replies(list(thread_to_sl.keys()), processed_ids)
    results: list[dict] = []
    for msg in inbound:
        sl_id = thread_to_sl.get(msg["thread_id"])
        if not sl_id:
            continue
        item = get_shortlist_joined(sl_id)
        if not item:
            continue
        res = _handle_inbound_reply(
            item=item,
            email_body=msg["body"] or "(empty reply body)",
            actor=actor,
            attachments=msg.get("attachments", []),
            message_id=msg["message_id"],
        )
        results.append(res)

    POLL_STATE["last_poll_at"] = utc_now()
    POLL_STATE["processed_total"] = int(POLL_STATE["processed_total"] or 0) + len(results)
    summary = f"Checked {len(thread_to_sl)} thread(s); processed {len(results)} new reply(ies)."
    POLL_STATE["last_poll_summary"] = summary
    return {
        "polled_threads": len(thread_to_sl),
        "new_replies": len(results),
        "results": results,
        "summary": summary,
    }


@app.post("/api/outreach/poll-gmail")
def poll_gmail_now():
    return poll_gmail_replies_sync(actor="Manual Gmail Poll")


@app.post("/api/outreach/reply")
def ingest_reply(body: ReplyBody):
    item = _require_shortlist(body.shortlist_id)
    return _handle_inbound_reply(item=item, email_body=body.email_body, actor=body.actor)


@app.post("/api/system/kill-switch")
def toggle_kill_switch(body: KillSwitchBody):
    set_system_flag("kill_switch_enabled", "true" if body.enabled else "false")
    log_audit(
        actor=body.actor,
        action="KILL_SWITCH_ON" if body.enabled else "KILL_SWITCH_OFF",
        details=(
            "All external outreach paused by operator."
            if body.enabled
            else "Kill-Switch released; approved outreach re-enabled."
        ),
    )
    return {"kill_switch_enabled": body.enabled}


@app.get("/api/audit")
def get_audit(req_id: str | None = None, limit: int = 50):
    return {"logs": list_audit_logs(req_id=req_id, limit=limit)}


@app.get("/api/drive/browse", response_class=HTMLResponse)
def browse_local_drive(path: str = Query(default="03_Shortlists_By_Req")):
    """Simple browsable view for local mirrored Drive folders."""
    root = get_local_drive_root().resolve()
    target = (root / path).resolve()
    if not str(target).startswith(str(root)) or not target.exists():
        raise HTTPException(status_code=404, detail="Local Drive path not found.")

    items_html = []
    for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        rel = entry.relative_to(root).as_posix()
        safe_name = html.escape(entry.name)
        if entry.is_dir():
            items_html.append(f'<li>📁 <a href="/api/drive/browse?path={html.escape(rel)}">{safe_name}/</a></li>')
        else:
            items_html.append(f'<li>📄 <a href="/local-drive/{html.escape(rel)}" target="_blank">{safe_name}</a></li>')

    parent_link = ""
    if target != root:
        parent_rel = target.parent.relative_to(root).as_posix()
        parent_link = f'<p><a href="/api/drive/browse?path={html.escape(parent_rel)}">← Back to parent folder</a></p>'

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Local Drive — {html.escape(path)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; padding: 24px; }}
  a {{ color: #38bdf8; text-decoration: none; }} a:hover {{ text-decoration: underline; }}
  ul {{ line-height: 1.9; font-size: 14px; }}
</style></head>
<body>
  <h2>Local Drive Mirror: <code>/{html.escape(path)}</code></h2>
  {parent_link}
  <ul>{''.join(items_html) or '<li><em>Folder is empty</em></li>'}</ul>
</body></html>"""
