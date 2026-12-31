"""Supervised Naukri Resume Ingest Helper (Human-in-the-Loop).

Opens a visible Chromium browser at https://recruit.naukri.com/ so the manager
can log in manually, complete OTP themselves, search Resdex, and click Download.
Every downloaded PDF/DOCX/TXT resume is saved into `naukri_downloads/` and
automatically uploaded to:
    POST {API_URL}/api/reqs/{REQ_ID}/upload-cv

No passwords, OTPs, or cookies are ever stored in code or sent anywhere.

Usage:
    # Full supervised browser mode (requires: pip install playwright && playwright install chromium)
    python3 naukri_browser_ingest.py --req-id REQ-2026-0101

    # Folder-watch test mode (no Naukri login or Playwright required — drop files into naukri_downloads/)
    python3 naukri_browser_ingest.py --req-id REQ-2026-0101 --watch-only
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

ALLOWED_EXT = {".pdf", ".docx", ".txt", ".md"}
DOWNLOAD_DIR = Path(__file__).resolve().parent / "naukri_downloads"
DEFAULT_API_URL = os.getenv("INFOSIGHT_API_URL", "https://infosight-rmg-agent.onrender.com").rstrip("/")
DEFAULT_USER = os.getenv("DEMO_USER", "infosight")


def upload_resume_to_backend(
    file_path: Path,
    api_url: str,
    req_id: str,
    username: str,
    password: str,
    source: str = "Naukri (Supervised)",
) -> bool:
    endpoint = f"{api_url.rstrip('/')}/api/reqs/{req_id}/upload-cv"
    auth = (username, password) if password else None
    try:
        with file_path.open("rb") as fh:
            resp = httpx.post(
                endpoint,
                files={"file": (file_path.name, fh)},
                data={"source": source, "actor": "Naukri Ingest Helper"},
                auth=auth,
                timeout=90.0,
            )
    except Exception as exc:
        print(f"[ERROR] Could not reach {endpoint}: {exc}")
        return False

    if resp.status_code == 200:
        data = resp.json()
        dup_tag = " [DUPLICATE cv_hash]" if data.get("duplicate") else ""
        print(
            f"[UPLOADED & SCORED]{dup_tag} {data.get('file_name')} -> "
            f"{data.get('candidate_id')} ({data.get('name')}) | "
            f"score={data.get('match_score')}% | {data.get('tier')} | "
            f"status={data.get('review_status')}"
        )
        if data.get("risk_flags"):
            print(f"   Risk flags: {', '.join(data['risk_flags'])}")
        return True

    print(f"[FAILED] HTTP {resp.status_code} for {file_path.name}: {resp.text[:250]}")
    return False


def watch_folder_loop(
    api_url: str,
    req_id: str,
    username: str,
    password: str,
) -> None:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    seen: set[str] = {
        p.name for p in DOWNLOAD_DIR.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXT
    }
    print(f"[WATCHING] Drop .pdf/.docx/.txt resumes into: {DOWNLOAD_DIR}")
    print(f"[TARGET]   {api_url}/api/reqs/{req_id}/upload-cv")
    if seen:
        print(f"[INFO]     Skipping {len(seen)} pre-existing file(s). Drop new files to upload.")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            for path in sorted(DOWNLOAD_DIR.iterdir()):
                if not path.is_file() or path.name.startswith("."):
                    continue
                if path.suffix.lower() not in ALLOWED_EXT:
                    continue
                if path.name in seen:
                    continue
                # Brief pause so OS finishes writing the file
                time.sleep(0.5)
                print(f"[CAPTURED] {path.name}")
                upload_resume_to_backend(path, api_url, req_id, username, password, source="Drop Folder Test")
                seen.add(path.name)
            time.sleep(1.5)
    except KeyboardInterrupt:
        print("\n[STOPPED] Folder watcher exited cleanly.")


def run_playwright_session(
    api_url: str,
    req_id: str,
    username: str,
    password: str,
    start_url: str = "https://recruit.naukri.com/",
) -> None:
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError:
        print(
            "[ERROR] Playwright is not installed yet. Run:\n"
            "  pip install playwright httpx\n"
            "  playwright install chromium\n"
            "Or run with --watch-only to test folder drops right now."
        )
        sys.exit(1)

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[STARTING] Opening visible Chromium at {start_url}")
    print(f"[TARGET]   {api_url}/api/reqs/{req_id}/upload-cv")
    print("[INFO]     Log in manually, complete OTP, search Resdex, and click 'Download resume'.")
    print("           Every downloaded resume will auto-upload & score. Close the browser window to exit.\n")

    def handle_download(download) -> None:
        suggested = download.suggested_filename or f"naukri_resume_{int(time.time())}.pdf"
        dest = DOWNLOAD_DIR / suggested
        download.save_as(str(dest))
        print(f"[CAPTURED] {dest.name}")
        if dest.suffix.lower() not in ALLOWED_EXT:
            print(f"[SKIPPED]  Unsupported file type: {dest.suffix}")
            return
        upload_resume_to_backend(dest, api_url, req_id, username, password, source="Naukri (Supervised)")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()
        page.on("download", handle_download)
        page.goto(start_url, wait_until="domcontentloaded")

        try:
            while browser.is_connected() and len(context.pages) > 0:
                page.wait_for_timeout(1000)
        except KeyboardInterrupt:
            print("\n[STOPPED] Closing browser session...")
        finally:
            if browser.is_connected():
                browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Infosight supervised Naukri CV ingest helper")
    parser.add_argument("--req-id", required=True, help="Target requirement ID (e.g. REQ-2026-0101)")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help=f"Backend URL (default: {DEFAULT_API_URL})")
    parser.add_argument("--user", default=DEFAULT_USER, help=f"Basic Auth username (default: {DEFAULT_USER})")
    parser.add_argument("--watch-only", action="store_true", help="Watch naukri_downloads/ without opening Chromium")
    args = parser.parse_args()

    password = os.getenv("DEMO_PASS", "")
    if not password and "onrender.com" in args.api_url:
        password = getpass.getpass(f"Enter DEMO_PASS for {args.user}@{args.api_url}: ")

    if args.watch_only:
        watch_folder_loop(args.api_url, args.req_id, args.user, password)
    else:
        run_playwright_session(args.api_url, args.req_id, args.user, password)


if __name__ == "__main__":
    main()
