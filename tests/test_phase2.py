"""Automated tests for Phase 2: Google Sheets MCP tools & safe 2-turn autonomous replies."""

from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

tmp_dir = tempfile.TemporaryDirectory()
os.environ["DB_PATH"] = str(Path(tmp_dir.name) / "test_phase2.db")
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
os.environ["MAX_AI_REPLY_TURNS"] = "2"
os.environ["DEMO_PASS"] = ""

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402


def run_tests() -> None:
    local_root = Path(os.environ["LOCAL_DRIVE_ROOT"])
    local_root.mkdir(parents=True, exist_ok=True)
    sheet_path = local_root / "candidate_sheet.csv"
    with sheet_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["Name", "Email", "Phone", "Skills", "Experience", "Notice Period", "Location", "CV Link"]
        )
        writer.writerow(
            [
                "Asha Sheet",
                "asha.sheet@example.com",
                "+91-9845099901",
                "Python, FastAPI, LangGraph, RAG, LLM, Docker",
                "6 years",
                "15 days",
                "Bengaluru (Hybrid)",
                "https://drive.google.com/file/d/fake-asha/view",
            ]
        )

    with TestClient(app) as client:
        # Create a requirement first
        req_res = client.post(
            "/api/reqs",
            json={
                "raw_jd": "Role: AI Engineer\nSkills: Python, FastAPI, LangGraph, RAG, LLM, Docker\nLocation: Bengaluru (Hybrid)\nNotice Ceiling: 30 days",
                "target_count": 10,
            },
        )
        assert req_res.status_code == 200, req_res.text
        req_id = req_res.json()["requirement"]["req_id"]

        # 1. Google Sheets sync (local CSV mirror fallback)
        sync_res = client.post("/api/sheets/sync", json={"req_id": req_id})
        assert sync_res.status_code == 200, sync_res.text
        assert sync_res.json()["imported_count"] == 1
        assert sync_res.json()["shortlisted_count"] == 1

        sl = client.get(f"/api/reqs/{req_id}/shortlist").json()["shortlist"]
        asha = next(c for c in sl if c["email_norm"] == "asha.sheet@example.com")
        sid_asha = asha["id"]

        # Approve & send -> verify automatic write-back to candidate_sheet.csv
        assert client.post(f"/api/shortlist/{sid_asha}/action", json={"action": "Approve"}).status_code == 200
        assert client.post("/api/outreach/send", json={"shortlist_id": sid_asha}).status_code == 200
        with sheet_path.open("r", encoding="utf-8", newline="") as fh:
            sheet_rows = list(csv.DictReader(fh))
        assert sheet_rows[0]["Stage"] == "INITIAL_SENT", sheet_rows[0]
        assert sheet_rows[0]["REQ ID"] == req_id, sheet_rows[0]

        # 2. Enable safe 2-turn autonomous replies
        ar = client.post("/api/system/auto-reply", json={"enabled": True})
        assert ar.status_code == 200 and ar.json()["enabled"] is True

        # Turn 1: Interested -> grounded auto-reply sent (no invented CTC!)
        r1 = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": sid_asha, "email_body": "Yes, interested! Tell me more."},
        ).json()
        assert r1["classification"]["bucket"] == "Interested"
        assert r1["auto_reply"]["sent"] is True
        assert r1["ai_reply_count"] == 1
        assert r1["needs_human"] is False

        # Verify write-back updated Last Reply Intent
        with sheet_path.open("r", encoding="utf-8", newline="") as fh:
            sheet_rows = list(csv.DictReader(fh))
        assert sheet_rows[0]["Last Reply Intent"] == "Interested", sheet_rows[0]

        # Turn 2: Interested -> auto-reply turn 2/2
        r2 = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": sid_asha, "email_body": "Tomorrow 2 PM IST works for me."},
        ).json()
        assert r2["auto_reply"]["sent"] is True
        assert r2["ai_reply_count"] == 2

        # Turn 3: Interested -> TURN CAP HIT! Hands off to human recruiter
        r3 = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": sid_asha, "email_body": "Sounds great, checking again."},
        ).json()
        assert r3["auto_reply"] is None
        assert r3["needs_human"] is True
        assert r3["ai_reply_count"] == 2

        # Verify full conversation history logged
        turns = client.get(f"/api/shortlist/{sid_asha}/turns").json()["turns"]
        assert len(turns) == 6, f"Expected 6 turns (1 initial + 3 in + 2 auto out), got {len(turns)}"
        assert not any("lpa" in t["body"].lower() or "ctc is" in t["body"].lower() for t in turns if t["auto_generated"])

        # 3. Rate/Notice Question -> HUMAN TAKEOVER (NO auto-reply)
        c2 = next(c for c in sl if c["id"] != sid_asha)
        r_rate = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": c2["id"], "email_body": "What is the CTC budget and client name?"},
        ).json()
        assert r_rate["classification"]["bucket"] == "Rate/Notice Question"
        assert r_rate["needs_human"] is True
        assert r_rate["auto_reply"] is None

        # 4. Out of Office -> reschedule, NO auto-reply
        c3 = next(c for c in sl if c["id"] not in {sid_asha, c2["id"]})
        r_ooo = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": c3["id"], "email_body": "I am out of office returning on Jan 5, 2027."},
        ).json()
        assert r_ooo["classification"]["bucket"] == "Out of Office"
        assert r_ooo["auto_reply"] is None
        assert r_ooo["followup_after"] and "Jan 5" in r_ooo["followup_after"]

        # 5. Not Interested -> polite close-the-loop auto-reply
        c4 = next(c for c in sl if c["id"] not in {sid_asha, c2["id"], c3["id"]})
        r_no = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": c4["id"], "email_body": "Not interested right now, thanks."},
        ).json()
        assert r_no["classification"]["bucket"] == "Not Interested"
        assert r_no["auto_reply"]["sent"] is True
        assert r_no["review_status"] == "CLOSED_NOT_INTERESTED"

        # 6. Unsubscribe/STOP -> single removal confirmation + global opt-out
        c5 = next(c for c in sl if c["id"] not in {sid_asha, c2["id"], c3["id"], c4["id"]})
        r_stop = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": c5["id"], "email_body": "STOP unsubscribe me"},
        ).json()
        assert r_stop["classification"]["bucket"] == "Unsubscribe/STOP"
        assert r_stop["auto_reply"]["sent"] is True
        assert r_stop["review_status"] == "OPTED_OUT"
        assert client.post("/api/outreach/send", json={"shortlist_id": c5["id"]}).status_code == 403

        # 7. Export endpoint works (CSV fallback or XLSX)
        exp = client.get("/api/resumes/export")
        assert exp.status_code == 200 and len(exp.content) > 50

        print("ALL PHASE 2 TESTS PASSED (Sheets sync/write-back + 2-turn autonomy + guardrails + export)")


if __name__ == "__main__":
    run_tests()
    tmp_dir.cleanup()
