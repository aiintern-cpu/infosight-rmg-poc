"""Automated tests for POST /api/reqs/{req_id}/upload-cv and naukri_adapter.py."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

tmp_dir = tempfile.TemporaryDirectory()
os.environ["DB_PATH"] = str(Path(tmp_dir.name) / "test_naukri.db")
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
from naukri_adapter import NaukriAdapter  # noqa: E402


def _build_docx_bytes(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )
    body = "".join(f"<w:p><w:r><w:t>{escape(ln)}</w:t></w:r></w:p>" for ln in lines)
    doc = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}<w:sectPr/></w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc)
    return buf.getvalue()


def run_tests() -> None:
    # Mock Naukri adapter check
    adapter = NaukriAdapter(mode="mock")
    mocks = adapter.search_candidates({"role_title": "AI Engineer", "must_have_skills": ["Python", "RAG"]})
    assert len(mocks) == 2 and mocks[0]["source"] == "naukri_mock"

    with TestClient(app) as client:
        req_res = client.post(
            "/api/reqs",
            json={
                "raw_jd": "Role: AI Engineer\nSkills: Python, FastAPI, LangGraph, RAG, LLM, Docker\nLocation: Bengaluru (Hybrid)\nNotice Ceiling: 30 days",
                "target_count": 5,
            },
        )
        assert req_res.status_code == 200
        req_id = req_res.json()["requirement"]["req_id"]

        docx_bytes = _build_docx_bytes(
            [
                "Riya Deshmukh",
                "Email: riya.resdex@example.com | Phone: +91-9845077777",
                "Location: Bengaluru (Hybrid)",
                "Experience: 7 years",
                "Notice Period: 15 days",
                "Skills: Python, FastAPI, LangGraph, RAG, LLM, Docker",
            ]
        )

        # First upload -> new candidate + PENDING_APPROVAL + Tier 1
        up1 = client.post(
            f"/api/reqs/{req_id}/upload-cv",
            files={"file": ("Riya_Deshmukh_Naukri.docx", docx_bytes)},
            data={"source": "Naukri (Supervised)"},
        )
        assert up1.status_code == 200, up1.text
        d1 = up1.json()
        assert d1["duplicate"] is False
        assert d1["tier"] == "Tier 1"
        assert d1["match_score"] >= 80
        assert d1["review_status"] == "PENDING_APPROVAL"

        # Appears in shortlist immediately
        sl = client.get(f"/api/reqs/{req_id}/shortlist").json()["shortlist"]
        assert any(c["email_norm"] == "riya.resdex@example.com" for c in sl)

        # Second identical upload -> flagged duplicate via SHA-256 cv_hash
        up2 = client.post(
            f"/api/reqs/{req_id}/upload-cv",
            files={"file": ("Riya_Copy.docx", docx_bytes)},
            data={"source": "Naukri (Supervised)"},
        )
        assert up2.status_code == 200
        assert up2.json()["duplicate"] is True
        assert up2.json()["candidate_id"] == d1["candidate_id"]

        # Unsupported file type rejected cleanly
        bad = client.post(
            f"/api/reqs/{req_id}/upload-cv",
            files={"file": ("malware.exe", b"nope")},
        )
        assert bad.status_code == 400

        print("ALL NAUKRI UPLOAD + DEDUPE + ADAPTER TESTS PASSED")


if __name__ == "__main__":
    run_tests()
    tmp_dir.cleanup()
