"""Automated tests for Phase 3 Autonomy Upgrades (A–E)."""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

tmp_dir = tempfile.TemporaryDirectory()
os.environ["DB_PATH"] = str(Path(tmp_dir.name) / "test_phase3.db")
os.environ["LOCAL_DRIVE_ROOT"] = str(Path(tmp_dir.name) / "local_drive")
os.environ["GEMINI_API_KEY"] = ""
os.environ["DRIVE_LIBRARY_ID"] = ""
os.environ["DRIVE_ROOT_ID"] = ""
os.environ["GOOGLE_CREDENTIALS_PATH"] = str(Path(tmp_dir.name) / "missing_creds.json")
os.environ["GOOGLE_TOKEN_PATH"] = str(Path(tmp_dir.name) / "missing_token.json")
os.environ["GOOGLE_CREDENTIALS_JSON"] = ""
os.environ["GOOGLE_TOKEN_JSON"] = ""
os.environ["SUPABASE_URL"] = ""
os.environ["SUPABASE_SERVICE_ROLE_KEY"] = ""
os.environ["CANDIDATE_SHEET_ID"] = ""
os.environ["DEMO_PASS"] = ""
os.environ["PUBSUB_WEBHOOK_TOKEN"] = "hook-secret"

from fastapi.testclient import TestClient  # noqa: E402
from app.db import update_shortlist  # noqa: E402
from app.main import app  # noqa: E402


def run_tests() -> None:
    with TestClient(app) as client:
        # 1. Unified autonomy settings toggle
        s0 = client.get("/api/autonomy/settings").json()
        assert s0["auto_approve_enabled"] is False
        s1 = client.post(
            "/api/autonomy/settings",
            json={
                "auto_approve_enabled": True,
                "followup_scheduler_enabled": True,
                "auto_calendar_booking_enabled": True,
                "digest_enabled": True,
                "auto_relax_notice_enabled": True,
            },
        ).json()
        assert s1["auto_approve_enabled"] is True
        assert s1["auto_calendar_booking_enabled"] is True

        # 2. (C) Green / Yellow Lane auto-approve + (D) auto-relax notice ceiling on GAP_PENDING
        req_res = client.post(
            "/api/reqs",
            json={
                "raw_jd": "Role: AI Engineer\nSkills: Python, FastAPI, LangGraph, RAG, LLM, Docker\nLocation: Bengaluru (Hybrid)\nNotice Ceiling: 30 days",
                "target_count": 10,
                "is_urgent": True,
            },
        )
        assert req_res.status_code == 200, req_res.text
        rd = req_res.json()
        req_id = rd["requirement"]["req_id"]
        assert rd["auto_approved_sent"] >= 1, "Expected Green-Lane candidate(s) to be auto-sent"
        assert rd["relaxed_notice_ceiling"] == 45

        sl = client.get(f"/api/reqs/{req_id}/shortlist").json()["shortlist"]
        greens = [c for c in sl if c["approval_lane"] == "GREEN"]
        yellows = [c for c in sl if c["approval_lane"] == "YELLOW"]
        assert greens and all(c["review_status"] == "INITIAL_SENT" for c in greens)
        assert yellows and any(c["review_status"] == "PENDING_APPROVAL" for c in yellows)

        # 3. (A) Autonomous Follow-Up & OOO Scheduler (+ Urgent R1/R2 3rd follow-up override)
        g0 = greens[0]
        old_ts = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat(timespec="seconds")
        update_shortlist(g0["id"], {"updated_at": old_ts})
        f1 = client.post("/api/autonomy/run-followups?ignore_quiet_hours=true").json()
        assert f1["ran"] is True and f1["sent"] >= 1
        sl_after = client.get(f"/api/reqs/{req_id}/shortlist").json()["shortlist"]
        g0_after = next(c for c in sl_after if c["id"] == g0["id"])
        assert g0_after["touch_count"] == 2 and g0_after["review_status"] == "FOLLOWUP_1_SENT"

        # Advance to touch 3 -> because req is urgent, touch 4 (followup_3) must unlock!
        update_shortlist(g0["id"], {"review_status": "FOLLOWUP_2_SENT", "touch_count": 3, "updated_at": old_ts})
        f_urg = client.post("/api/autonomy/run-followups?ignore_quiet_hours=true").json()
        assert any(i["shortlist_id"] == g0["id"] and i["template_key"] == "followup_3" for i in f_urg["items"])

        # OOO candidate whose return date has passed resumes automatically
        if len(greens) > 1:
            g1 = greens[1]
            past_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
            update_shortlist(
                g1["id"],
                {
                    "review_status": "INITIAL_SENT",
                    "touch_count": 1,
                    "last_reply_bucket": "Out of Office",
                    "followup_after": past_date,
                    "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
            )
            f_ooo = client.post("/api/autonomy/run-followups?ignore_quiet_hours=true").json()
            assert any(i["shortlist_id"] == g1["id"] for i in f_ooo["items"])

        # 4. (B) Google Calendar free slots + auto-booking on Interested reply with slot
        slots = client.get("/api/calendar/slots?days_ahead=3").json()["slots"]
        assert len(slots) >= 3
        book_target = yellows[0]
        reply_slot = client.post(
            "/api/outreach/reply",
            json={
                "shortlist_id": book_target["id"],
                "email_body": "Yes interested! Tomorrow at 3 PM works well for a quick call.",
            },
        ).json()
        assert reply_slot["review_status"] == "INTERVIEW_SCHEDULED"
        assert reply_slot["meeting_link"] and "meet.google.com" in reply_slot["meeting_link"]

        # 5. (D) RMG Digest preview & send
        dig = client.get("/api/autonomy/digest").json()
        assert dig["gap_pending_count"] >= 1
        assert dig["interested_count"] >= 1
        sent_dig = client.post("/api/autonomy/send-digest", json={"recipient": "rmg@example.com"}).json()
        assert sent_dig["email_receipt"] is not None

        # 6. (E) Email-to-Intake [REQ] & Gmail Pub/Sub push webhook
        intake_bad = client.post("/api/intake/email", json={"subject": "Just a JD", "body": "Role: AI Engineer"})
        assert intake_bad.status_code == 400
        intake_ok = client.post(
            "/api/intake/email",
            json={
                "subject": "[REQ] Data Engineer Hyderabad",
                "body": "Role: Data Engineer\nSkills: Snowflake, dbt, SQL, Python\nLocation: Hyderabad (Hybrid)\nNotice: 45 days",
                "sender_email": "lead@example.com",
            },
        )
        assert intake_ok.status_code == 200
        assert intake_ok.json()["requirement"]["req_id"].startswith("REQ-")

        assert client.post("/api/webhooks/gmail-pubsub", json={}).status_code == 403
        payload = base64.b64encode(json.dumps({"emailAddress": "test@example.com", "historyId": "123"}).encode()).decode()
        pub_ok = client.post(
            "/api/webhooks/gmail-pubsub?token=hook-secret",
            json={"message": {"data": payload}},
        )
        assert pub_ok.status_code == 200 and pub_ok.json()["ok"] is True

        print("ALL PHASE 3 AUTONOMY TESTS (A-E) PASSED")


if __name__ == "__main__":
    run_tests()
    tmp_dir.cleanup()
