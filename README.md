# Infosight AI — Internal Recruiting & RMG Agent (Google Drive + Gmail POC)

Local POC that takes a Job Description (JD), searches your internal Google Drive CV library first, deduplicates by SHA-256 `cv_hash`, scores candidates with structured evidence, pauses for human approval in a 3-column web dashboard, sends templated outreach via Gmail, respects guardrails & a global Kill-Switch, and tracks/classifies replies automatically.

## Out-of-the-Box Local Mode vs. Live Google Mode

- **Local POC Mode (Default — zero credentials needed):** Automatically uses `./local_drive/` (pre-seeded with 7 realistic sample CVs including 1 duplicate, 1 long notice period, and 1 wrong location), deterministic parsing/scoring fallback, and simulated Gmail receipts.
- **Live Google + Gemini Mode:** Activates automatically once you add `.env` with `GEMINI_API_KEY`, `DRIVE_LIBRARY_ID`, `DRIVE_ROOT_ID`, and place your OAuth Desktop App `credentials.json` in this folder.

## Quick Start

```bash
cd /Users/samrudhsm/Documents/infosight-rmg-poc
python3 -m uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000 in your browser.

## Google Cloud Setup (Live Mode)

1. In [Google Cloud Console](https://console.cloud.google.com/), create project `infosight-rmg-poc`.
2. Enable **Google Drive API** and **Gmail API**.
3. Configure the **OAuth Consent Screen** (Internal, or External/Testing with your Gmail as a test user).
4. Create **OAuth 2.0 Client ID (Desktop App)** credentials and download `credentials.json` into this directory.
5. In Google Drive, create two folders and copy their IDs from the URL into `.env`:
   - `00_Internal_CV_Library` → `DRIVE_LIBRARY_ID`
   - `03_Shortlists_By_Req` → `DRIVE_ROOT_ID`
6. Copy `.env.example` to `.env`, fill in `GEMINI_API_KEY`, `DRIVE_LIBRARY_ID`, and `DRIVE_ROOT_ID`, and restart the server.

## End-to-End Verification Checklist

1. Paste an AI Engineer JD (with target count `10`) → verify `REQ-YYYY-NNNN` plus `01_CVs/`, `02_Parsed_Profiles/`, `03_Outreach_Logs/` are created.
2. Confirm the duplicate CV in `00_Internal_CV_Library` is skipped via SHA-256 `cv_hash`.
3. Confirm requesting `10` CVs when fewer match returns matched candidates + `GAP_PENDING`.
4. Click **Approve** → **Send Email** → simulate or receive reply `"What is the CTC?"` → verify stop-on-reply and `Rate/Notice Question` classification.
5. Flip **Pause All (Kill-Switch)** ON → confirm sending is blocked and logged.

Run the automated test script:

```bash
python3 tests/test_poc.py
```
