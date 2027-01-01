"""Custom Google Drive, Gmail & Guardrail tools wrapped as MCP tools.

Automatically uses:
- Live Google Drive API + Gmail API when `credentials.json`, `DRIVE_LIBRARY_ID`,
  and `DRIVE_ROOT_ID` are configured.
- Local mirrored Drive folders (`./local_drive/`) + simulated Gmail receipts
  when credentials are not yet configured, so the full POC works immediately.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import zipfile
from email.message import EmailMessage
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import yaml

from app.db import (
    BASE_DIR,
    get_candidate,
    get_shortlist_status,
    is_kill_switch_enabled,
    is_opted_out,
    utc_now,
)

# Optional FastMCP registration so this module can also be run as an MCP server
try:
    from fastmcp import FastMCP

    mcp = FastMCP("infosight-rmg-tools")
except Exception:  # pragma: no cover - optional runtime dependency
    mcp = None  # type: ignore[assignment]

GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.readonly",
]

SAMPLE_CVS: dict[str, str] = {
    "Ananya_Rao_AI_Engineer_CV.txt": """Ananya Rao
Email: ananya.rao@example.com
Phone: +91-9845011101
Location: Bengaluru (Hybrid)
Experience: 7 years
Notice Period: 30 days
Summary: Senior AI Engineer specializing in Python, FastAPI, LangGraph, Gemini/LLM applications, RAG pipelines, Vector Databases, Docker, and GCP.
Skills: Python, FastAPI, LangGraph, LLM, Gemini, RAG, PostgreSQL, Docker, GCP, Evaluation
Highlights: Built enterprise document extraction and internal recruiting copilot using FastAPI and LangGraph reducing screening time by 60%.
""",
    "Karthik_Nair_GenAI_Engineer_CV.txt": """Karthik Nair
Email: karthik.nair@example.com
Phone: +91-9845011102
Location: Bengaluru (Hybrid)
Experience: 6 years
Notice Period: 15 days
Summary: Generative AI & Backend Engineer building production RAG systems, FastAPI microservices, and MCP tool integrations.
Skills: Python, FastAPI, GenAI, RAG, LLM, MCP, SQLite, PostgreSQL, AWS, Docker
Highlights: Shipped multi-agent workflow orchestration with human-in-the-loop approval gates and structured JSON outputs.
""",
    "Meera_Iyer_ML_LLM_CV.txt": """Meera Iyer
Email: meera.iyer@example.com
Phone: +91-9845011103
Location: Bengaluru (Remote/Hybrid)
Experience: 8 years
Notice Period: 20 days
Summary: Staff ML & AI Engineer focused on Gemini API, prompt evaluation, Python APIs, semantic search, and cloud deployment.
Skills: Python, Gemini, LLM, RAG, FastAPI, LangGraph, PyTorch, GCP, Kubernetes, SQL
Highlights: Designed structured scoring rubrics and automated reply classification pipelines in production.
""",
    "Rohan_Kulkarni_AI_Backend_CV.txt": """Rohan Kulkarni
Email: rohan.kulkarni@example.com
Phone: +91-9845011104
Location: Bengaluru (Hybrid)
Experience: 5 years
Notice Period: 30 days
Summary: Python AI Engineer experienced with FastAPI, LLM orchestration, Google Drive API integrations, and SQL databases.
Skills: Python, FastAPI, LLM, RAG, Google Drive API, SQL, Docker, CI/CD, LangGraph
Highlights: Built OAuth-backed Drive ingestion service processing thousands of PDF/DOCX documents daily.
""",
    # Exact duplicate of Ananya_Rao_AI_Engineer_CV.txt to verify SHA-256 cv_hash deduplication
    "Ananya_Rao_DUPLICATE_Copy.txt": """Ananya Rao
Email: ananya.rao@example.com
Phone: +91-9845011101
Location: Bengaluru (Hybrid)
Experience: 7 years
Notice Period: 30 days
Summary: Senior AI Engineer specializing in Python, FastAPI, LangGraph, Gemini/LLM applications, RAG pipelines, Vector Databases, Docker, and GCP.
Skills: Python, FastAPI, LangGraph, LLM, Gemini, RAG, PostgreSQL, Docker, GCP, Evaluation
Highlights: Built enterprise document extraction and internal recruiting copilot using FastAPI and LangGraph reducing screening time by 60%.
""",
    # Edge case: Long notice period (90 days)
    "Vikram_Desai_Long_Notice_CV.txt": """Vikram Desai
Email: vikram.desai@example.com
Phone: +91-9845011105
Location: Bengaluru (Hybrid)
Experience: 9 years
Notice Period: 90 days
Summary: Lead AI Architect working on Python, FastAPI, LLM platforms, RAG, and LangGraph agents.
Skills: Python, FastAPI, LLM, RAG, LangGraph, GCP, Kubernetes, PostgreSQL
Highlights: Led 12-person ML platform team; currently serving a 90-day non-negotiable notice period.
""",
    # Edge case: Wrong location (Onsite Mumbai)
    "Priya_Sharma_Mumbai_Onsite_CV.txt": """Priya Sharma
Email: priya.sharma@example.com
Phone: +91-9845011106
Location: Mumbai (Onsite)
Experience: 6 years
Notice Period: 30 days
Summary: AI Engineer with strong Python, FastAPI, and RAG experience based in Mumbai; open to Mumbai onsite roles only.
Skills: Python, FastAPI, RAG, LLM, SQL, Docker
Highlights: Built customer support assistant for BFSI client in Mumbai. Cannot relocate to Bengaluru.
""",
}


def _mcp_tool(fn):
    if mcp is not None:
        mcp.tool()(fn)
    return fn


def get_local_drive_root() -> Path:
    raw = os.getenv("LOCAL_DRIVE_ROOT", "local_drive")
    path = Path(raw)
    if not path.is_absolute():
        path = BASE_DIR / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_credentials_path() -> Path:
    raw = os.getenv("GOOGLE_CREDENTIALS_PATH", "credentials.json")
    path = Path(raw)
    return path if path.is_absolute() else BASE_DIR / path


def get_token_path() -> Path:
    raw = os.getenv("GOOGLE_TOKEN_PATH", "token.json")
    path = Path(raw)
    return path if path.is_absolute() else BASE_DIR / path


def _has_google_credentials_json() -> bool:
    return bool(os.getenv("GOOGLE_CREDENTIALS_JSON", "").strip()) or get_credentials_path().exists()


def _has_google_token_json() -> bool:
    return bool(os.getenv("GOOGLE_TOKEN_JSON", "").strip()) or get_token_path().exists()


def is_live_drive_configured() -> bool:
    return (
        (_has_google_credentials_json() or _has_google_token_json())
        and bool(os.getenv("DRIVE_LIBRARY_ID", "").strip())
        and bool(os.getenv("DRIVE_ROOT_ID", "").strip())
    )


def is_live_gmail_configured() -> bool:
    return _has_google_credentials_json() or _has_google_token_json()


def _load_json_env(var_name: str) -> dict[str, Any] | None:
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Also support base64-encoded JSON strings for easier cloud env pasting
        decoded = base64.b64decode(raw).decode("utf-8")
        return json.loads(decoded)


def _get_google_creds():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    using_env_token = False

    token_env = _load_json_env("GOOGLE_TOKEN_JSON")
    token_path = get_token_path()
    if token_env:
        creds = Credentials.from_authorized_user_info(token_env, GOOGLE_SCOPES)
        using_env_token = True
    elif token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), GOOGLE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            if not using_env_token:
                token_path.write_text(creds.to_json(), encoding="utf-8")
        else:
            creds_env = _load_json_env("GOOGLE_CREDENTIALS_JSON")
            if creds_env and not get_credentials_path().exists():
                raise RuntimeError(
                    "GOOGLE_TOKEN_JSON is missing or lacks a refresh_token. "
                    "Generate token.json locally once, then paste its JSON into GOOGLE_TOKEN_JSON on Render."
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(get_credentials_path()), GOOGLE_SCOPES
            )
            creds = flow.run_local_server(port=0)
            token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def _get_drive_service():
    from googleapiclient.discovery import build

    return build("drive", "v3", credentials=_get_google_creds())


def _get_gmail_service():
    from googleapiclient.discovery import build

    return build("gmail", "v1", credentials=_get_google_creds())


def ensure_local_library_seeded() -> Path:
    """Create local mirrored Drive roots and seed sample CVs if empty."""
    root = get_local_drive_root()
    lib = root / "00_Internal_CV_Library"
    shortlists = root / "03_Shortlists_By_Req"
    lib.mkdir(parents=True, exist_ok=True)
    shortlists.mkdir(parents=True, exist_ok=True)

    existing = [p for p in lib.iterdir() if p.is_file() and not p.name.startswith(".")]
    if not existing:
        for filename, content in SAMPLE_CVS.items():
            (lib / filename).write_text(content, encoding="utf-8")
    return lib


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract readable text from PDF, DOCX, or TXT bytes with stdlib fallbacks."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(io.BytesIO(data))
            return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        except Exception:
            # Fallback: extract printable ASCII strings if pypdf is unavailable
            decoded = data.decode("latin-1", errors="ignore")
            chunks = re.findall(r"[A-Za-z0-9@._+:/(),\-\n ]{6,}", decoded)
            return "\n".join(chunks).strip()

    if suffix == ".docx":
        try:
            from docx import Document  # type: ignore[import-not-found]

            doc = Document(io.BytesIO(data))
            return "\n".join(p.text for p in doc.paragraphs).strip()
        except Exception:
            # Pure-stdlib DOCX XML extraction
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    xml_bytes = zf.read("word/document.xml")
                root = ET.fromstring(xml_bytes)
                texts = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
                return " ".join(texts).strip()
            except Exception:
                return data.decode("utf-8", errors="ignore").strip()

    return data.decode("utf-8", errors="ignore").strip()


def _create_drive_folder(service: Any, name: str, parent_id: str) -> dict[str, str]:
    metadata = {
        "name": name,
        "mimeType": "application/vnd.google-apps.folder",
        "parents": [parent_id],
    }
    folder = service.files().create(body=metadata, fields="id, name, webViewLink").execute()
    return {
        "id": folder["id"],
        "url": folder.get("webViewLink", f"https://drive.google.com/drive/folders/{folder['id']}"),
    }


@_mcp_tool
def provision_req_folders(req_id: str) -> dict[str, str]:
    """Create REQ folder inside 03_Shortlists_By_Req plus 01_CVs, 02_Parsed_Profiles, 03_Outreach_Logs."""
    if is_live_drive_configured():
        service = _get_drive_service()
        root_id = os.getenv("DRIVE_ROOT_ID", "").strip()
        req_folder = _create_drive_folder(service, req_id, root_id)
        cvs = _create_drive_folder(service, "01_CVs", req_folder["id"])
        profiles = _create_drive_folder(service, "02_Parsed_Profiles", req_folder["id"])
        logs = _create_drive_folder(service, "03_Outreach_Logs", req_folder["id"])
        return {
            "mode": "google_drive",
            "req_folder_id": req_folder["id"],
            "req_folder_url": req_folder["url"],
            "cvs_folder_id": cvs["id"],
            "cvs_folder_url": cvs["url"],
            "profiles_folder_id": profiles["id"],
            "profiles_folder_url": profiles["url"],
            "logs_folder_id": logs["id"],
            "logs_folder_url": logs["url"],
        }

    # Local mirrored Drive mode
    ensure_local_library_seeded()
    root = get_local_drive_root()
    req_dir = root / "03_Shortlists_By_Req" / req_id
    cvs_dir = req_dir / "01_CVs"
    profiles_dir = req_dir / "02_Parsed_Profiles"
    logs_dir = req_dir / "03_Outreach_Logs"
    for d in (cvs_dir, profiles_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    return {
        "mode": "local_mirror",
        "req_folder_id": f"local:03_Shortlists_By_Req/{req_id}",
        "req_folder_url": f"/api/drive/browse?path=03_Shortlists_By_Req/{req_id}",
        "cvs_folder_id": f"local:03_Shortlists_By_Req/{req_id}/01_CVs",
        "cvs_folder_url": f"/api/drive/browse?path=03_Shortlists_By_Req/{req_id}/01_CVs",
        "profiles_folder_id": f"local:03_Shortlists_By_Req/{req_id}/02_Parsed_Profiles",
        "profiles_folder_url": f"/api/drive/browse?path=03_Shortlists_By_Req/{req_id}/02_Parsed_Profiles",
        "logs_folder_id": f"local:03_Shortlists_By_Req/{req_id}/03_Outreach_Logs",
        "logs_folder_url": f"/api/drive/browse?path=03_Shortlists_By_Req/{req_id}/03_Outreach_Logs",
    }


@_mcp_tool
def list_and_download_cvs(library_folder_id: str | None = None) -> list[dict[str, Any]]:
    """List PDF/DOCX/TXT resumes in 00_Internal_CV_Library, extract text, and compute SHA-256 cv_hash."""
    results: list[dict[str, Any]] = []
    allowed_ext = {".pdf", ".docx", ".txt", ".md"}

    if is_live_drive_configured():
        from googleapiclient.http import MediaIoBaseDownload

        service = _get_drive_service()
        folder_id = (library_folder_id or os.getenv("DRIVE_LIBRARY_ID", "")).strip()
        query = f"'{folder_id}' in parents and trashed = false"
        response = (
            service.files()
            .list(q=query, pageSize=100, fields="files(id, name, mimeType, webViewLink)")
            .execute()
        )
        for item in response.get("files", []):
            name = item["name"]
            mime_type = item.get("mimeType", "")
            is_gdoc = mime_type == "application/vnd.google-apps.document"
            if not is_gdoc and Path(name).suffix.lower() not in allowed_ext:
                continue
            buf = io.BytesIO()
            if is_gdoc:
                request = service.files().export_media(fileId=item["id"], mimeType="text/plain")
            else:
                request = service.files().get_media(fileId=item["id"])
            downloader = MediaIoBaseDownload(buf, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            raw_bytes = buf.getvalue()
            extracted = (
                raw_bytes.decode("utf-8", errors="ignore").strip()
                if is_gdoc
                else extract_text_from_bytes(name, raw_bytes)
            )
            results.append(
                {
                    "file_id": item["id"],
                    "filename": name,
                    "cv_hash": compute_sha256(raw_bytes),
                    "text": extracted,
                    "web_url": item.get("webViewLink", ""),
                }
            )
        return results

    # Local mirrored Drive mode
    lib_dir = ensure_local_library_seeded()
    for path in sorted(lib_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in allowed_ext:
            continue
        raw_bytes = path.read_bytes()
        rel = f"00_Internal_CV_Library/{path.name}"
        results.append(
            {
                "file_id": f"local:{rel}",
                "filename": path.name,
                "cv_hash": compute_sha256(raw_bytes),
                "text": extract_text_from_bytes(path.name, raw_bytes),
                "web_url": f"/local-drive/{rel}",
            }
        )
    return results


@_mcp_tool
def copy_cv_to_shortlist(file_id: str, target_01_cvs_id: str, filename: str | None = None) -> dict[str, str]:
    """Copy a matched CV into the requirement's 01_CVs/ folder."""
    if is_live_drive_configured() and not file_id.startswith("local:"):
        service = _get_drive_service()
        body: dict[str, Any] = {"parents": [target_01_cvs_id]}
        if filename:
            body["name"] = filename
        copied = service.files().copy(fileId=file_id, body=body, fields="id, name, webViewLink").execute()
        return {
            "id": copied["id"],
            "url": copied.get("webViewLink", f"https://drive.google.com/file/d/{copied['id']}/view"),
        }

    root = get_local_drive_root()
    src_rel = file_id.removeprefix("local:")
    dst_rel_dir = target_01_cvs_id.removeprefix("local:")
    src = root / src_rel
    dst_dir = root / dst_rel_dir
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_name = filename or src.name
    dst = dst_dir / dst_name
    if src.exists():
        shutil.copy2(src, dst)
    rel_url = f"/local-drive/{dst_rel_dir}/{dst_name}"
    return {"id": f"local:{dst_rel_dir}/{dst_name}", "url": rel_url}


@_mcp_tool
def upload_json_to_drive(folder_id: str, filename: str, data: dict[str, Any]) -> dict[str, str]:
    """Upload a JSON artifact to 02_Parsed_Profiles/ or 03_Outreach_Logs/."""
    payload = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")

    if is_live_drive_configured() and not folder_id.startswith("local:"):
        from googleapiclient.http import MediaIoBaseUpload

        service = _get_drive_service()
        metadata = {"name": filename, "parents": [folder_id]}
        media = MediaIoBaseUpload(io.BytesIO(payload), mimetype="application/json", resumable=False)
        uploaded = service.files().create(
            body=metadata, media_body=media, fields="id, name, webViewLink"
        ).execute()
        return {
            "id": uploaded["id"],
            "url": uploaded.get("webViewLink", f"https://drive.google.com/file/d/{uploaded['id']}/view"),
        }

    root = get_local_drive_root()
    rel_dir = folder_id.removeprefix("local:")
    target_dir = root / rel_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / filename
    target.write_bytes(payload)
    return {"id": f"local:{rel_dir}/{filename}", "url": f"/local-drive/{rel_dir}/{filename}"}


@_mcp_tool
def check_guardrails(req_id: str, candidate_id: str) -> dict[str, Any]:
    """Enforce kill-switch, global opt-out suppression, stop-on-reply, and touch_count < 3."""
    if is_kill_switch_enabled():
        return {"allowed": False, "reason": "Global Kill-Switch (Pause All) is ON."}

    cand = get_candidate(candidate_id)
    if not cand:
        return {"allowed": False, "reason": f"Candidate {candidate_id} not found."}

    if is_opted_out(cand["email_norm"]):
        return {
            "allowed": False,
            "reason": f"Candidate {cand['email_norm']} is in global opt_outs suppression list.",
        }

    sl = get_shortlist_status(req_id, candidate_id)
    if not sl:
        return {"allowed": False, "reason": f"Shortlist row not found for {req_id}/{candidate_id}."}

    if sl["review_status"] in {"REPLIED", "OPTED_OUT", "REJECTED", "STOPPED"}:
        return {
            "allowed": False,
            "reason": f"Blocked by status '{sl['review_status']}' (stop-on-reply / opt-out / rejected).",
        }

    if sl["review_status"] not in {"APPROVED", "INITIAL_SENT", "FOLLOWUP_1_SENT"}:
        return {
            "allowed": False,
            "reason": f"Human approval required before sending (current status: {sl['review_status']}).",
        }

    if int(sl["touch_count"]) >= 3:
        return {"allowed": False, "reason": "Touch limit reached (touch_count >= 3)."}

    return {"allowed": True, "reason": "OK"}


def load_email_templates() -> dict[str, dict[str, str]]:
    template_path = BASE_DIR / "app" / "templates" / "email.yaml"
    with template_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def render_email_template(
    template_key: str,
    candidate_name: str,
    req_row: dict[str, Any],
) -> dict[str, str]:
    templates = load_email_templates()
    tpl = templates.get(template_key) or templates["initial"]
    skills = req_row.get("must_have_skills", [])
    if isinstance(skills, str):
        try:
            skills = json.loads(skills)
        except json.JSONDecodeError:
            skills = [skills]
    ctx = {
        "candidate_name": candidate_name,
        "candidate_first_name": candidate_name.split()[0] if candidate_name else "there",
        "req_id": req_row["req_id"],
        "role_title": req_row["role_title"],
        "location": req_row["location"],
        "work_mode": req_row.get("work_mode", "Hybrid"),
        "notice_ceiling": req_row.get("notice_ceiling", 30),
        "skills_summary": ", ".join(skills) if skills else "relevant experience",
    }
    return {
        "subject": tpl["subject"].format(**ctx),
        "body": tpl["body"].format(**ctx),
    }


@_mcp_tool
def send_gmail_message(
    to_email: str,
    subject: str,
    body: str,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Send an approved email via Gmail API, or simulate a receipt in local POC mode."""
    if is_live_gmail_configured():
        service = _get_gmail_service()
        msg = EmailMessage()
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content(body)
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
        payload: dict[str, Any] = {"raw": raw}
        if thread_id:
            payload["threadId"] = thread_id
        sent = service.users().messages().send(userId="me", body=payload).execute()
        return {
            "mode": "gmail_api",
            "message_id": sent["id"],
            "thread_id": sent.get("threadId", thread_id or sent["id"]),
            "to": to_email,
            "subject": subject,
            "sent_at": utc_now(),
        }

    # Simulated Gmail receipt in local POC mode
    digest = compute_sha256(f"{to_email}|{subject}|{utc_now()}".encode("utf-8"))[:12]
    return {
        "mode": "simulated_gmail",
        "message_id": f"sim-msg-{digest}",
        "thread_id": thread_id or f"sim-thr-{digest}",
        "to": to_email,
        "subject": subject,
        "body_preview": body[:240],
        "sent_at": utc_now(),
    }


@_mcp_tool
def upload_bytes_to_drive(
    folder_id: str,
    filename: str,
    data: bytes,
    mime_type: str = "application/pdf",
) -> dict[str, str]:
    """Upload binary bytes (e.g., PDF/DOCX reply attachment) to Drive or local mirror."""
    if is_live_drive_configured() and not folder_id.startswith("local:"):
        from googleapiclient.http import MediaIoBaseUpload

        service = _get_drive_service()
        metadata = {"name": filename, "parents": [folder_id]}
        media = MediaIoBaseUpload(io.BytesIO(data), mimetype=mime_type, resumable=False)
        uploaded = service.files().create(
            body=metadata, media_body=media, fields="id, name, webViewLink"
        ).execute()
        return {
            "id": uploaded["id"],
            "url": uploaded.get("webViewLink", f"https://drive.google.com/file/d/{uploaded['id']}/view"),
        }

    root = get_local_drive_root()
    rel_dir = folder_id.removeprefix("local:")
    target_dir = root / rel_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / filename
    target.write_bytes(data)
    return {"id": f"local:{rel_dir}/{filename}", "url": f"/local-drive/{rel_dir}/{filename}"}


def _strip_quoted_reply(text: str) -> str:
    """Keep only the candidate's fresh reply, removing quoted outreach template text."""
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^On .+ wrote:\s*$", stripped, re.IGNORECASE):
            break
        if stripped.startswith("-----Original Message-----"):
            break
        if stripped.startswith(">"):
            continue
        lines.append(line)
    cleaned = "\n".join(lines).strip()
    return cleaned if cleaned else text.strip()


def _extract_gmail_parts(
    service: Any,
    message_id: str,
    payload: dict[str, Any],
) -> tuple[str, str, list[dict[str, Any]]]:
    """Recursively extract (plain_text, html_text, attachment_dicts) from a Gmail payload."""
    plain_chunks: list[str] = []
    html_chunks: list[str] = []
    attachments: list[dict[str, Any]] = []

    def _walk(part: dict[str, Any]) -> None:
        mime = part.get("mimeType", "")
        filename = part.get("filename") or ""
        body = part.get("body") or {}

        if filename and Path(filename).suffix.lower() in {".pdf", ".docx", ".txt"}:
            att_id = body.get("attachmentId")
            raw_b64 = body.get("data")
            raw_bytes = b""
            if raw_b64:
                raw_bytes = base64.urlsafe_b64decode(raw_b64 + "==")
            elif att_id:
                att = (
                    service.users()
                    .messages()
                    .attachments()
                    .get(userId="me", messageId=message_id, id=att_id)
                    .execute()
                )
                att_data = att.get("data", "")
                if att_data:
                    raw_bytes = base64.urlsafe_b64decode(att_data + "==")
            if raw_bytes:
                attachments.append(
                    {
                        "filename": filename,
                        "mime_type": mime or "application/octet-stream",
                        "data": raw_bytes,
                    }
                )
        elif mime == "text/plain" and body.get("data"):
            plain_chunks.append(base64.urlsafe_b64decode(body["data"] + "==").decode("utf-8", errors="ignore"))
        elif mime == "text/html" and body.get("data"):
            html_chunks.append(base64.urlsafe_b64decode(body["data"] + "==").decode("utf-8", errors="ignore"))

        for child in part.get("parts") or []:
            _walk(child)

    _walk(payload)
    return "\n".join(plain_chunks).strip(), "\n".join(html_chunks).strip(), attachments


@_mcp_tool
def fetch_thread_replies(
    thread_ids: list[str],
    processed_ids: set[str],
) -> list[dict[str, Any]]:
    """Fetch new inbound Gmail messages for tracked thread_ids, including PDF/DOCX attachments."""
    if not is_live_gmail_configured() or not thread_ids:
        return []

    service = _get_gmail_service()
    found: list[dict[str, Any]] = []

    for thread_id in thread_ids:
        if not thread_id or thread_id.startswith("sim-thr-"):
            continue
        try:
            thread = service.users().threads().get(userId="me", id=thread_id, format="full").execute()
        except Exception as exc:
            print(f"[mcp_tools] Failed to fetch Gmail thread {thread_id}: {exc}")
            continue

        for idx, msg in enumerate(thread.get("messages", [])):
            # First message in a thread is always our outbound initial outreach
            if idx == 0:
                continue
            msg_id = msg.get("id", "")
            if not msg_id or msg_id in processed_ids:
                continue

            headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
            plain_text, html_text, attachments = _extract_gmail_parts(
                service, msg_id, msg.get("payload", {})
            )
            raw_body = plain_text
            if not raw_body and html_text:
                raw_body = re.sub(r"<[^>]+>", " ", html_text)
                raw_body = re.sub(r"\s+", " ", raw_body).strip()
            clean_body = _strip_quoted_reply(raw_body)

            found.append(
                {
                    "message_id": msg_id,
                    "thread_id": thread_id,
                    "from_header": headers.get("from", ""),
                    "subject": headers.get("subject", ""),
                    "body": clean_body,
                    "attachments": attachments,
                }
            )
    return found


# --- Google Sheets / Excel Candidate Database MCP Tools ---


def _get_sheets_service():
    from googleapiclient.discovery import build

    return build("sheets", "v4", credentials=_get_google_creds())


def _col_index_to_letter(idx: int) -> str:
    """Convert 0-based column index to A1 column letter (0->A, 25->Z, 26->AA)."""
    letters = ""
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _normalize_sheet_row(row_index: int, header_map: dict[str, str]) -> dict[str, Any]:
    def _pick(*keys: str) -> str:
        for k in keys:
            for hk, hv in header_map.items():
                if hk.strip().lower() == k.lower() and str(hv).strip():
                    return str(hv).strip()
        return ""

    name = _pick("name", "candidate name", "full name")
    email = _pick("email", "email id", "email address").lower()
    phone = re.sub(r"[^\d+]", "", _pick("phone", "mobile", "contact", "phone number"))
    raw_skills = _pick("skills", "primary skills", "key skills", "tech stack")
    skills = [s.strip() for s in re.split(r"[,;|/]", raw_skills) if s.strip()]

    exp_str = _pick("experience", "experience years", "years exp", "exp")
    exp_match = re.search(r"\d+(?:\.\d+)?", exp_str)
    years_exp = float(exp_match.group(0)) if exp_match else 0.0

    notice_str = _pick("notice period", "notice", "notice days")
    if "immediate" in notice_str.lower():
        notice_days = 0
    else:
        nm = re.search(r"\d{1,3}", notice_str)
        notice_days = int(nm.group(0)) if nm else 30

    location = _pick("location", "city", "current location") or "Unknown"
    cv_link = _pick("cv link", "resume link", "cv url", "drive link")
    last_contacted = _pick("last contacted", "last contact")
    stage = _pick("stage", "status")

    cv_hash = compute_sha256(f"sheet:{email or name.lower()}".encode("utf-8"))
    return {
        "row_index": row_index,  # 1-indexed spreadsheet row (row 1 = headers)
        "name": name or "Unknown Candidate",
        "email_norm": email,
        "phone_e164": phone,
        "skills": skills,
        "years_exp": years_exp,
        "notice_days": notice_days,
        "location": location,
        "cv_link": cv_link,
        "last_contacted": last_contacted,
        "stage": stage,
        "cv_hash": cv_hash,
    }


def _get_local_sheet_path() -> Path:
    return get_local_drive_root() / "candidate_sheet.csv"


@_mcp_tool
def read_candidate_sheet(
    sheet_id: str | None = None,
    tab_name: str | None = None,
) -> dict[str, Any]:
    """Read all candidate rows from a Google Sheet (or local CSV mirror fallback)."""
    import csv

    sid = (sheet_id or os.getenv("CANDIDATE_SHEET_ID", "")).strip()
    tab = (tab_name or os.getenv("CANDIDATE_SHEET_TAB", "Candidates")).strip()

    if sid and not sid.startswith("local:") and is_live_drive_configured():
        service = _get_sheets_service()
        rng = f"'{tab}'!A1:Z1000"
        try:
            resp = service.spreadsheets().values().get(spreadsheetId=sid, range=rng).execute()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read Google Sheet '{sid}' tab '{tab}'. "
                "Make sure Google Sheets API is enabled in Google Cloud Console, the sheet is shared "
                f"with your Google account, and OAuth token includes spreadsheets scope. Details: {exc}"
            ) from exc
        values = resp.get("values", [])
        if not values:
            return {"mode": "google_sheets", "sheet_id": sid, "tab_name": tab, "rows": []}
        headers = [str(h).strip() for h in values[0]]
        parsed_rows = []
        for idx, row_vals in enumerate(values[1:], start=2):
            row_map = {
                headers[i]: (str(row_vals[i]).strip() if i < len(row_vals) else "")
                for i in range(len(headers))
                if headers[i]
            }
            if any(row_map.values()):
                parsed_rows.append(_normalize_sheet_row(idx, row_map))
        return {"mode": "google_sheets", "sheet_id": sid, "tab_name": tab, "rows": parsed_rows}

    # Local CSV mirror fallback (for offline testing / pre-OAuth POC)
    csv_path = _get_local_sheet_path()
    if not csv_path.exists():
        return {"mode": "local_csv", "sheet_id": "local:candidate_sheet.csv", "tab_name": tab, "rows": []}

    parsed_rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row_map in enumerate(reader, start=2):
            if any(str(v or "").strip() for v in row_map.values()):
                parsed_rows.append(_normalize_sheet_row(idx, {k: str(v or "") for k, v in row_map.items()}))
    return {"mode": "local_csv", "sheet_id": "local:candidate_sheet.csv", "tab_name": tab, "rows": parsed_rows}


@_mcp_tool
def write_back_to_sheet(
    sheet_id: str | None,
    row_index: int,
    updates: dict[str, Any],
    tab_name: str | None = None,
) -> dict[str, Any]:
    """Write updated Stage, Match %, Last Reply Intent, REQ ID, etc. back to a candidate row."""
    import csv

    sid = (sheet_id or os.getenv("CANDIDATE_SHEET_ID", "")).strip()
    tab = (tab_name or os.getenv("CANDIDATE_SHEET_TAB", "Candidates")).strip()
    if row_index < 2 or not updates:
        return {"updated": False, "reason": "Invalid row_index or empty updates."}

    if sid and not sid.startswith("local:") and is_live_drive_configured():
        service = _get_sheets_service()
        hdr_resp = (
            service.spreadsheets().values().get(spreadsheetId=sid, range=f"'{tab}'!A1:Z1").execute()
        )
        headers = [str(h).strip() for h in (hdr_resp.get("values") or [[]])[0]]
        lower_to_col = {h.lower(): i for i, h in enumerate(headers)}
        batch_data = []

        for col_name, value in updates.items():
            key = col_name.strip().lower()
            if key in lower_to_col:
                col_idx = lower_to_col[key]
            else:
                col_idx = len(headers)
                headers.append(col_name.strip())
                lower_to_col[key] = col_idx
                batch_data.append(
                    {
                        "range": f"'{tab}'!{_col_index_to_letter(col_idx)}1",
                        "values": [[col_name.strip()]],
                    }
                )
            batch_data.append(
                {
                    "range": f"'{tab}'!{_col_index_to_letter(col_idx)}{row_index}",
                    "values": [[str(value)]],
                }
            )

        service.spreadsheets().values().batchUpdate(
            spreadsheetId=sid,
            body={"valueInputOption": "USER_ENTERED", "data": batch_data},
        ).execute()
        return {"updated": True, "mode": "google_sheets", "row_index": row_index, "fields": list(updates.keys())}

    # Local CSV mirror write-back
    csv_path = _get_local_sheet_path()
    if not csv_path.exists():
        return {"updated": False, "reason": "Local candidate_sheet.csv not found."}

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return {"updated": False, "reason": "Empty CSV."}

    headers = rows[0]
    lower_to_col = {h.strip().lower(): i for i, h in enumerate(headers)}
    target_idx = row_index - 1
    while len(rows) <= target_idx:
        rows.append([""] * len(headers))

    for col_name, value in updates.items():
        key = col_name.strip().lower()
        if key in lower_to_col:
            cidx = lower_to_col[key]
        else:
            cidx = len(headers)
            headers.append(col_name.strip())
            lower_to_col[key] = cidx
            for r in rows[1:]:
                r.append("")
        while len(rows[target_idx]) <= cidx:
            rows[target_idx].append("")
        rows[target_idx][cidx] = str(value)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerows(rows)
    return {"updated": True, "mode": "local_csv", "row_index": row_index, "fields": list(updates.keys())}


# --- Google Calendar MCP Tools (Screening Call Booking) ---


def _get_calendar_service():
    from googleapiclient.discovery import build

    return build("calendar", "v3", credentials=_get_google_creds())


def _has_calendar_scope() -> bool:
    try:
        creds = _get_google_creds()
        scopes = getattr(creds, "scopes", None) or []
        return any("calendar" in s for s in scopes)
    except Exception:
        return False


@_mcp_tool
def get_free_calendar_slots(days_ahead: int = 3, duration_minutes: int = 20) -> dict[str, Any]:
    """Return free 20-minute screening slots (11:00–16:00 IST) via Google Calendar API or fallback."""
    from datetime import datetime, timedelta, timezone

    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist)
    candidate_days = []
    d = now_ist.date() + timedelta(days=1)
    while len(candidate_days) < max(1, min(14, days_ahead)):
        if d.weekday() < 5:  # Mon-Fri
            candidate_days.append(d)
        d += timedelta(days=1)

    proposed = []
    for day in candidate_days:
        for hour, minute in ((11, 0), (11, 30), (12, 0), (14, 0), (15, 0), (15, 30)):
            start = datetime(day.year, day.month, day.day, hour, minute, tzinfo=ist)
            end = start + timedelta(minutes=duration_minutes)
            proposed.append((start, end))

    if is_live_gmail_configured() and _has_calendar_scope():
        try:
            service = _get_calendar_service()
            t_min = proposed[0][0].isoformat()
            t_max = proposed[-1][1].isoformat()
            fb = service.freebusy().query(
                body={
                    "timeMin": t_min,
                    "timeMax": t_max,
                    "timeZone": "Asia/Kolkata",
                    "items": [{"id": "primary"}],
                }
            ).execute()
            busy = fb.get("calendars", {}).get("primary", {}).get("busy", [])
            busy_ranges = [
                (
                    datetime.fromisoformat(b["start"].replace("Z", "+00:00")),
                    datetime.fromisoformat(b["end"].replace("Z", "+00:00")),
                )
                for b in busy
            ]
            free_slots = []
            for start, end in proposed:
                overlaps = any(start < bend and end > bstart for bstart, bend in busy_ranges)
                if not overlaps:
                    free_slots.append(
                        {
                            "iso_start": start.isoformat(),
                            "iso_end": end.isoformat(),
                            "label": start.strftime("%a %d %b, %I:%M %p IST"),
                        }
                    )
            return {"mode": "google_calendar", "slots": free_slots[:8]}
        except Exception as exc:
            print(f"[calendar] Live freebusy failed, using deterministic slots: {exc}")

    return {
        "mode": "simulated_calendar",
        "slots": [
            {
                "iso_start": start.isoformat(),
                "iso_end": end.isoformat(),
                "label": start.strftime("%a %d %b, %I:%M %p IST"),
            }
            for start, end in proposed[:8]
        ],
    }


@_mcp_tool
def book_screening_call(
    email: str,
    slot_time: str,
    req_id: str,
    candidate_name: str = "Candidate",
    role_title: str = "Screening Call",
    duration_minutes: int = 20,
) -> dict[str, Any]:
    """Book a 20-minute screening call with a Google Meet link (Calendar API or simulated)."""
    from datetime import datetime, timedelta, timezone

    try:
        start = datetime.fromisoformat(slot_time.replace("Z", "+00:00"))
    except ValueError:
        ist = timezone(timedelta(hours=5, minutes=30))
        start = (datetime.now(ist) + timedelta(days=1)).replace(hour=15, minute=0, second=0, microsecond=0)
    end = start + timedelta(minutes=duration_minutes)

    if is_live_gmail_configured() and _has_calendar_scope():
        try:
            service = _get_calendar_service()
            event_body = {
                "summary": f"Infosight Screening: {candidate_name} — {role_title} ({req_id})",
                "description": f"Automated 20-minute RMG screening call for {req_id}.",
                "start": {"dateTime": start.isoformat(), "timeZone": "Asia/Kolkata"},
                "end": {"dateTime": end.isoformat(), "timeZone": "Asia/Kolkata"},
                "attendees": [{"email": email}],
                "conferenceData": {
                    "createRequest": {
                        "requestId": f"infosight-{req_id}-{int(start.timestamp())}",
                        "conferenceSolutionKey": {"type": "hangoutsMeet"},
                    }
                },
            }
            created = (
                service.events()
                .insert(calendarId="primary", body=event_body, conferenceDataVersion=1, sendUpdates="all")
                .execute()
            )
            meet_link = created.get("hangoutLink") or created.get("htmlLink", "")
            return {
                "mode": "google_calendar",
                "event_id": created["id"],
                "meeting_link": meet_link,
                "iso_start": start.isoformat(),
                "iso_end": end.isoformat(),
                "label": start.strftime("%a %d %b, %I:%M %p IST"),
            }
        except Exception as exc:
            print(f"[calendar] Live booking failed, using simulated Meet link: {exc}")

    code = compute_sha256(f"{email}|{req_id}|{start.isoformat()}".encode("utf-8"))[:10]
    return {
        "mode": "simulated_calendar",
        "event_id": f"sim-evt-{code}",
        "meeting_link": f"https://meet.google.com/sim-{code[:3]}-{code[3:7]}-{code[7:10]}",
        "iso_start": start.isoformat(),
        "iso_end": end.isoformat(),
        "label": start.strftime("%a %d %b, %I:%M %p IST"),
    }


# --- Event-Driven Gmail Pub/Sub watch() & Email-to-Intake ([REQ]) ---


@_mcp_tool
def register_gmail_watch(topic_name: str | None = None) -> dict[str, Any]:
    """Register Gmail API users().watch() push notifications to a Google Cloud Pub/Sub topic."""
    topic = (topic_name or os.getenv("GMAIL_PUBSUB_TOPIC", "")).strip()
    if not topic:
        raise RuntimeError(
            "GMAIL_PUBSUB_TOPIC is not set (e.g. projects/<project-id>/topics/infosight-gmail)."
        )
    if not is_live_gmail_configured():
        raise RuntimeError("Live Gmail credentials are required to register Gmail watch().")

    service = _get_gmail_service()
    res = (
        service.users()
        .watch(userId="me", body={"topicName": topic, "labelIds": ["INBOX"]})
        .execute()
    )
    return {"watching": True, "topic": topic, "history_id": res.get("historyId"), "expiration": res.get("expiration")}


def fetch_req_intake_emails(processed_ids: set[str]) -> list[dict[str, Any]]:
    """Fetch unread Gmail messages whose subject contains [REQ] for Email-to-Intake."""
    if not is_live_gmail_configured():
        return []

    service = _get_gmail_service()
    try:
        listed = (
            service.users()
            .messages()
            .list(userId="me", q='subject:"[REQ]" is:unread', maxResults=10)
            .execute()
        )
    except Exception as exc:
        print(f"[intake] Failed to list [REQ] emails: {exc}")
        return []

    found: list[dict[str, Any]] = []
    for ref in listed.get("messages", []):
        msg_id = ref.get("id", "")
        if not msg_id or msg_id in processed_ids:
            continue
        msg = service.users().messages().get(userId="me", id=msg_id, format="full").execute()
        headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
        plain_text, html_text, _ = _extract_gmail_parts(service, msg_id, msg.get("payload", {}))
        body = plain_text
        if not body and html_text:
            body = re.sub(r"<[^>]+>", " ", html_text)
            body = re.sub(r"\s+", " ", body).strip()
        found.append(
            {
                "message_id": msg_id,
                "thread_id": msg.get("threadId", ""),
                "from_header": headers.get("from", ""),
                "subject": headers.get("subject", ""),
                "body": _strip_quoted_reply(body),
            }
        )
    return found
