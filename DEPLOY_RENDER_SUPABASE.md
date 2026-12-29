# Deploy to Render + Supabase (Client Demo Guide)

## Step 1: Set Up Supabase Database (5 mins)

1. Go to https://supabase.com → **Start your project** → create a free project (e.g., `infosight-rmg-poc`).
2. Open **SQL Editor** (left sidebar) → **New Query**.
3. Copy and paste the entire contents of [`supabase/schema.sql`](supabase/schema.sql) and click **Run**.
   *(This creates all 7 tables + indexes + default `kill_switch_enabled = false`.)*
4. Go to **Project Settings** → **API** (or **Data API** / **API Keys**) and copy:
   - **Project URL** → `SUPABASE_URL`
   - **`service_role` key** (keep secret!) → `SUPABASE_SERVICE_ROLE_KEY`

---

## Step 2: Push Code to a Private GitHub Repo (2 mins)

> `.gitignore` already blocks `.env`, `credentials.json`, `token.json`, `data/`, and `local_drive/`, so your secrets will **not** be pushed.

```bash
cd /Users/samrudhsm/Documents/infosight-rmg-poc
git init
git add .
git status   # double-check .env, credentials.json, token.json are NOT listed!
git commit -m "Infosight RMG Agent POC — Render + Supabase ready"
```
Create a **private** repo on GitHub, then push it:
```bash
git remote add origin https://github.com/<your-username>/infosight-rmg-poc.git
git branch -M main
git push -u origin main
```

---

## Step 3: Deploy on Render (5 mins)

1. Go to https://render.com → **New +** → **Blueprint** (or **Web Service**) and connect your GitHub repo.
   *(Render automatically detects `render.yaml`!)*
2. Fill in the secret **Environment Variables** in Render:

| Env Var | Value |
|---|---|
| `GEMINI_API_KEY` | Your Gemini API key from `.env` |
| `SUPABASE_URL` | From Supabase Project Settings → API |
| `SUPABASE_SERVICE_ROLE_KEY` | `service_role` key from Supabase |
| `DRIVE_LIBRARY_ID` | `1C03V7qQX2_hqz_liKatls9W4L-uemDjF` |
| `DRIVE_ROOT_ID` | `1bsWa90ii8ZUMd_j5UUUcYNm1wMlEE5Yb` |
| `GOOGLE_CREDENTIALS_JSON` | Full JSON contents of `credentials.json` (paste on 1 line) |
| `GOOGLE_TOKEN_JSON` | Full JSON contents of `token.json` (paste on 1 line) |
| `DEMO_USER` | `infosight` (or anything you want) |
| `DEMO_PASS` | A strong password for tomorrow's client demo |

3. Click **Apply / Deploy** and wait ~2 minutes.
4. Open `https://<your-app>.onrender.com/api/system/status` (enter `DEMO_USER` / `DEMO_PASS`) and confirm all 4 modes are live:
   - `"db_mode": "supabase"`
   - `"drive_mode": "google_drive"`
   - `"gmail_mode": "gmail_api"`
   - `"gemini_mode": "gemini_api"`

> **Tip for tomorrow's demo:** Render's free plan sleeps after 15 mins of inactivity. Open the URL 2 minutes before your client joins so it wakes up cleanly!
