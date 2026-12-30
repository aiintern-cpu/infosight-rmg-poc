"""Automated end-to-end verification covering the 5 POC checklist items."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Use an isolated temporary DB + local Drive mirror so the workspace stays clean
tmp_dir = tempfile.TemporaryDirectory()
os.environ["DB_PATH"] = str(Path(tmp_dir.name) / "test_rmg.db")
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
os.environ["DEMO_PASS"] = ""

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402


def run_tests() -> None:
    with TestClient(app) as client:
        # 1. Paste AI Engineer JD (target 10) -> 3 folders created + GAP_PENDING + dedupe check
        res = client.post(
            "/api/reqs",
            json={
                "raw_jd": (
                    "Role: AI Engineer\n"
                    "Skills: Python, FastAPI, LangGraph, RAG, LLM, Docker\n"
                    "Location: Bengaluru (Hybrid)\n"
                    "Notice Ceiling: 30 days max"
                ),
                "target_count": 10,
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        req = data["requirement"]
        req_id = req["req_id"]

        # Verify 3 folders exist on disk
        for key in ("cvs_folder_id", "profiles_folder_id", "logs_folder_id"):
            rel = data["folders"][key].removeprefix("local:")
            assert (Path(os.environ["LOCAL_DRIVE_ROOT"]) / rel).is_dir(), f"Missing {rel}"

        # 2. Duplicate PDF/TXT skipped via SHA-256 cv_hash
        assert data["duplicates_skipped"] == 1, f"Expected 1 duplicate skipped, got {data['duplicates_skipped']}"

        # 3. Requested 10 CVs when fewer match -> GAP_PENDING
        assert req["status"] == "GAP_PENDING", f"Expected GAP_PENDING, got {req['status']}"
        assert data["gap_count"] > 0, "Expected positive gap_count"
        assert data["matched_count"] >= 4, f"Expected >=4 matched CVs, got {data['matched_count']}"

        sl_res = client.get(f"/api/reqs/{req_id}/shortlist")
        assert sl_res.status_code == 200
        shortlist = sl_res.json()["shortlist"]
        assert shortlist[0]["tier"] == "Tier 1"
        target_id = shortlist[0]["id"]

        # Verify edge cases (long notice period & wrong location flagged as risk)
        all_risks = " | ".join(
            rf for item in shortlist for rf in item["risk_flags"]
        ).lower()
        assert "notice period" in all_risks, f"Expected notice period risk flag, got: {all_risks}"

        # Sending before human approval must be blocked
        pre_send = client.post("/api/outreach/send", json={"shortlist_id": target_id})
        assert pre_send.status_code == 403, f"Expected 403 before approval, got {pre_send.status_code}"

        # 4. Approve -> Send email -> Reply "What is the CTC?" -> stop-on-reply & Rate/Notice Question
        act = client.post(f"/api/shortlist/{target_id}/action", json={"action": "Approve"})
        assert act.status_code == 200 and act.json()["review_status"] == "APPROVED"

        sent = client.post("/api/outreach/send", json={"shortlist_id": target_id})
        assert sent.status_code == 200, sent.text
        assert sent.json()["review_status"] == "INITIAL_SENT"
        assert sent.json()["touch_count"] == 1

        reply = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": target_id, "email_body": "What is the CTC?"},
        )
        assert reply.status_code == 200, reply.text
        assert reply.json()["classification"]["bucket"] == "Rate/Notice Question"
        assert reply.json()["review_status"] == "REPLIED"

        # Stop-on-reply must block follow-up send
        blocked_followup = client.post("/api/outreach/send", json={"shortlist_id": target_id})
        assert blocked_followup.status_code == 403, "Expected stop-on-reply block"

        # Opt-out suppression test on second candidate
        second_id = shortlist[1]["id"]
        client.post(f"/api/shortlist/{second_id}/action", json={"action": "Approve"})
        opt = client.post(
            "/api/outreach/reply",
            json={"shortlist_id": second_id, "email_body": "STOP unsubscribe me please"},
        )
        assert opt.status_code == 200
        assert opt.json()["classification"]["bucket"] == "Unsubscribe/STOP"
        assert opt.json()["review_status"] == "OPTED_OUT"
        blocked_optout = client.post("/api/outreach/send", json={"shortlist_id": second_id})
        assert blocked_optout.status_code == 403

        # 5. Kill-Switch ON -> sending blocked and logged
        third_id = shortlist[2]["id"]
        client.post(f"/api/shortlist/{third_id}/action", json={"action": "Approve"})
        ks = client.post("/api/system/kill-switch", json={"enabled": True})
        assert ks.status_code == 200 and ks.json()["kill_switch_enabled"] is True

        blocked_ks = client.post("/api/outreach/send", json={"shortlist_id": third_id})
        assert blocked_ks.status_code == 403, "Expected Kill-Switch block"
        assert "kill-switch" in blocked_ks.json()["detail"].lower()

        audit = client.get(f"/api/audit?req_id={req_id}").json()["logs"]
        actions = [a["action"] for a in audit]
        assert "OUTREACH_BLOCKED" in actions
        assert "OUTREACH_SENT" in actions
        assert "REPLY_CLASSIFIED" in actions

        # Verify GET /api/resumes & drive_sync metadata in /api/system/status
        resumes_res = client.get("/api/resumes")
        assert resumes_res.status_code == 200, resumes_res.text
        rj = resumes_res.json()
        assert rj["total_resumes"] == len(rj["resumes"]) >= 4
        assert rj["drive_sync"]["status"] == "synced"
        assert rj["drive_sync"]["last_synced_at"] is not None
        assert "library_folder_id" in rj["drive_sync"]
        required_fields = {
            "candidate_id", "name", "email", "phone", "skills",
            "experience_years", "notice_period_days", "location",
            "file_name", "drive_cv_url", "cv_hash", "risk_flags", "parsed_at",
        }
        assert required_fields.issubset(rj["resumes"][0].keys())

        # Optional filters
        risky = client.get("/api/resumes?has_risk_flags=true").json()["resumes"]
        assert all(bool(r["risk_flags"]) for r in risky)
        clean = client.get("/api/resumes?has_risk_flags=false").json()["resumes"]
        assert all(not r["risk_flags"] for r in clean)
        searched = client.get("/api/resumes?search=ananya").json()["resumes"]
        assert len(searched) == 1 and "ananya" in searched[0]["name"].lower()

        # /api/system/status also exposes drive_sync
        sys_st = client.get("/api/system/status").json()
        assert sys_st["drive_sync"]["status"] == "synced"
        assert sys_st["drive_sync"]["last_synced_at"] == rj["drive_sync"]["last_synced_at"]

        # Dashboard HTML & healthcheck served cleanly
        html_res = client.get("/")
        assert html_res.status_code == 200 and "Infosight AI" in html_res.text
        hz = client.get("/healthz")
        assert hz.status_code == 200 and hz.json()["db_mode"] == "sqlite"

        # Demo Basic Auth middleware blocks unauthenticated requests when DEMO_PASS is set
        os.environ["DEMO_USER"] = "infosight"
        os.environ["DEMO_PASS"] = "demo-secret-123"
        try:
            assert client.get("/healthz").status_code == 200
            assert client.get("/api/system/status").status_code == 401
            ok_auth = client.get("/api/system/status", auth=("infosight", "demo-secret-123"))
            assert ok_auth.status_code == 200 and ok_auth.json()["demo_auth_enabled"] is True
        finally:
            os.environ["DEMO_PASS"] = ""

        print("ALL 5 E2E CHECKLIST TESTS + RENDER/DEMO-AUTH CHECKS PASSED")
        print(f"  req_id={req_id}, matched={data['matched_count']}/10, dupes_skipped={data['duplicates_skipped']}, gap={data['gap_count']}")
        print(f"  audit events logged: {len(audit)}")


if __name__ == "__main__":
    run_tests()
    tmp_dir.cleanup()
