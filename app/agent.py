"""Gemini API brain (Structured Outputs) + 5-stage pipeline runner.

Automatically uses:
- Gemini API (`google-genai`) when `GEMINI_API_KEY` is configured.
- Clean deterministic extraction/scoring/classification fallback when running
  without an API key so the full POC can be tested immediately.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

KNOWN_SKILLS = [
    "Python",
    "FastAPI",
    "LangGraph",
    "LLM",
    "Gemini",
    "GenAI",
    "RAG",
    "MCP",
    "SQL",
    "PostgreSQL",
    "SQLite",
    "Docker",
    "Kubernetes",
    "GCP",
    "AWS",
    "PyTorch",
    "Snowflake",
    "dbt",
    "Playwright",
    "Terraform",
    "SAP",
    "Vector Databases",
    "Google Drive API",
]

KNOWN_CITIES = [
    "Bengaluru",
    "Bangalore",
    "Hyderabad",
    "Mumbai",
    "Pune",
    "Chennai",
    "Delhi",
    "Noida",
    "Gurugram",
    "Remote",
]


class ParsedJD(BaseModel):
    role_title: str = Field(description="Concise job title")
    must_have_skills: list[str] = Field(description="Core required technical skills")
    location: str = Field(description="Target city or Remote")
    work_mode: str = Field(description="Hybrid, Onsite, or Remote")
    notice_ceiling_days: int = Field(description="Maximum acceptable notice period in days")


class ParsedCandidateScore(BaseModel):
    name: str
    email: str
    phone: str = ""
    location: str = "Unknown"
    years_exp: float = 0
    notice_days: int = 30
    match_score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_must_haves: list[str]
    risk_flags: list[str]
    evidence_notes: str


ReplyBucket = Literal[
    "Interested",
    "Rate/Notice Question",
    "Not Interested",
    "Out of Office",
    "Unsubscribe/STOP",
]


class ReplyClassification(BaseModel):
    bucket: ReplyBucket
    reasoning: str
    should_stop: bool
    should_opt_out: bool


def is_gemini_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _get_genai_client():
    from google import genai

    return genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())


def _extract_skills(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for skill in KNOWN_SKILLS:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, lower):
            found.append(skill)
    return found


def _normalize_city(text: str) -> str:
    lower = text.lower()
    for city in KNOWN_CITIES:
        if city.lower() in lower:
            return "Bengaluru" if city.lower() == "bangalore" else city
    return "Bengaluru"


def parse_jd(raw_text: str) -> dict[str, Any]:
    """Parse a raw Job Description into structured JSON using Gemini or fallback."""
    if is_gemini_configured():
        try:
            client = _get_genai_client()
            model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            response = client.models.generate_content(
                model=model,
                contents=(
                    "Extract structured recruiting requirement fields from this Job Description.\n\n"
                    f"JD:\n{raw_text}"
                ),
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ParsedJD,
                },
            )
            return ParsedJD.model_validate_json(response.text).model_dump()
        except Exception as exc:  # pragma: no cover - fallback for API issues
            print(f"[agent] Gemini parse_jd failed, using fallback: {exc}")

    # Deterministic fallback parser
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    first_line = lines[0] if lines else "AI Engineer"
    role_match = re.search(r"(?:role|title|position)\s*[:\-]\s*(.+)", raw_text, re.IGNORECASE)
    role_title = role_match.group(1).strip()[:80] if role_match else first_line[:80]

    skills = _extract_skills(raw_text)
    if not skills:
        skills = ["Python", "FastAPI", "LLM", "RAG"]

    location = _normalize_city(raw_text)
    lower = raw_text.lower()
    if "remote" in lower and "hybrid" not in lower:
        work_mode = "Remote"
    elif "onsite" in lower or "on-site" in lower:
        work_mode = "Onsite"
    else:
        work_mode = "Hybrid"

    notice_match = re.search(r"(\d{1,3})\s*(?:day|days|d)\s*(?:max|notice|ceiling)?", lower)
    if "immediate" in lower:
        notice_ceiling = 15
    elif notice_match:
        notice_ceiling = max(0, min(180, int(notice_match.group(1))))
    else:
        notice_ceiling = 30

    return ParsedJD(
        role_title=role_title,
        must_have_skills=skills,
        location=location,
        work_mode=work_mode,
        notice_ceiling_days=notice_ceiling,
    ).model_dump()


def parse_and_score_cv(jd_json: dict[str, Any], cv_text: str) -> dict[str, Any]:
    """Parse candidate resume and score against jd_json with evidence and risk flags."""
    if len(cv_text.strip()) < 40:
        return ParsedCandidateScore(
            name="Unreadable / Scanned CV",
            email="unknown@example.com",
            phone="",
            location="Unknown",
            years_exp=0,
            notice_days=30,
            match_score=45,
            matched_skills=[],
            missing_must_haves=list(jd_json.get("must_have_skills", [])),
            risk_flags=[
                "Possible scanned/image-only PDF or empty text layer — manual review required"
            ],
            evidence_notes="Very little selectable text extracted from resume (<40 chars).",
        ).model_dump()

    if is_gemini_configured():
        try:
            client = _get_genai_client()
            model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            prompt = (
                "Parse the candidate CV and evaluate it strictly against the Job Description JSON. "
                "Provide honest matched_skills, missing_must_haves, risk_flags (e.g. long notice period, "
                "location mismatch), concise evidence_notes, and match_score from 0 to 100.\n\n"
                f"JD JSON:\n{json.dumps(jd_json, indent=2)}\n\n"
                f"CV Text:\n{cv_text}"
            )
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ParsedCandidateScore,
                },
            )
            return ParsedCandidateScore.model_validate_json(response.text).model_dump()
        except Exception as exc:  # pragma: no cover - fallback for API issues
            print(f"[agent] Gemini parse_and_score_cv failed, using fallback: {exc}")

    # Deterministic fallback parser + scorer
    lines = [ln.strip() for ln in cv_text.splitlines() if ln.strip()]
    name = lines[0][:80] if lines else "Unknown Candidate"

    email_match = re.search(r"[\w.\-+]+@[\w\-]+\.[\w.\-]+", cv_text)
    email = email_match.group(0).lower() if email_match else "unknown@example.com"

    phone_match = re.search(r"\+?\d[\d\-\s]{8,16}\d", cv_text)
    phone = phone_match.group(0).strip() if phone_match else ""

    loc_match = re.search(r"location\s*[:\-]\s*(.+)", cv_text, re.IGNORECASE)
    raw_loc = loc_match.group(1).strip() if loc_match else _normalize_city(cv_text)

    exp_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:years|yrs)", cv_text, re.IGNORECASE)
    years_exp = float(exp_match.group(1)) if exp_match else 4.0

    notice_match = re.search(r"notice\s*(?:period)?\s*[:\-]?\s*(\d{1,3})\s*day", cv_text, re.IGNORECASE)
    notice_missing = False
    if "immediate" in cv_text.lower():
        notice_days = 0
    elif notice_match:
        notice_days = int(notice_match.group(1))
    else:
        notice_days = 30
        notice_missing = True

    must_haves: list[str] = jd_json.get("must_have_skills", []) or ["Python", "FastAPI", "LLM"]
    cv_skills = {s.lower() for s in _extract_skills(cv_text)}
    matched = [s for s in must_haves if s.lower() in cv_skills or s.lower() in cv_text.lower()]
    missing = [s for s in must_haves if s not in matched]

    skill_ratio = len(matched) / max(1, len(must_haves))
    score = round(skill_ratio * 80) + min(15, int(years_exp * 2))

    risk_flags: list[str] = []
    if notice_missing:
        risk_flags.append("Notice period not specified — verify on call")
    notice_ceiling = int(jd_json.get("notice_ceiling_days", 30))
    if notice_days > notice_ceiling:
        risk_flags.append(f"Notice period ({notice_days}d) exceeds ceiling ({notice_ceiling}d)")
        score -= 18

    jd_loc = str(jd_json.get("location", "")).lower()
    jd_mode = str(jd_json.get("work_mode", "")).lower()
    cand_loc_lower = raw_loc.lower()
    if jd_loc and jd_mode != "remote" and jd_loc != "remote":
        city_match = (jd_loc in cand_loc_lower) or (
            jd_loc == "bengaluru" and "bangalore" in cand_loc_lower
        )
        if not city_match and "remote" not in cand_loc_lower:
            risk_flags.append(f"Location mismatch: candidate in {raw_loc}, role in {jd_json.get('location')}")
            score -= 22

    if missing:
        risk_flags.append(f"Missing skills: {', '.join(missing[:3])}")

    score = max(0, min(100, score))
    evidence = (
        f"{years_exp:g} yrs exp | Location: {raw_loc} | Notice: {notice_days}d. "
        f"Matched {len(matched)}/{len(must_haves)} must-have skills ({', '.join(matched) or 'none'})."
    )

    return ParsedCandidateScore(
        name=name,
        email=email,
        phone=phone,
        location=raw_loc,
        years_exp=years_exp,
        notice_days=notice_days,
        match_score=score,
        matched_skills=matched,
        missing_must_haves=missing,
        risk_flags=risk_flags,
        evidence_notes=evidence,
    ).model_dump()


def classify_reply(email_body: str) -> dict[str, Any]:
    """Classify candidate reply into one of the 5 fixed buckets."""
    if is_gemini_configured():
        try:
            client = _get_genai_client()
            model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            response = client.models.generate_content(
                model=model,
                contents=(
                    "Classify this candidate recruiting email reply into EXACTLY one bucket: "
                    "'Interested', 'Rate/Notice Question', 'Not Interested', 'Out of Office', "
                    "or 'Unsubscribe/STOP'. Always set should_stop=true on human replies "
                    "(false only for Out of Office). Set should_opt_out=true only for 'Unsubscribe/STOP'.\n\n"
                    f"Reply:\n{email_body}"
                ),
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ReplyClassification,
                },
            )
            return ReplyClassification.model_validate_json(response.text).model_dump()
        except Exception as exc:  # pragma: no cover - fallback for API issues
            print(f"[agent] Gemini classify_reply failed, using fallback: {exc}")

    lower = email_body.strip().lower()
    if any(k in lower for k in ("stop", "unsubscribe", "remove me", "opt out", "do not contact")):
        return ReplyClassification(
            bucket="Unsubscribe/STOP",
            reasoning="Contains opt-out keyword; add to global suppression list.",
            should_stop=True,
            should_opt_out=True,
        ).model_dump()

    if any(k in lower for k in ("out of office", "ooo", "vacation", "auto-reply", "away from")):
        return ReplyClassification(
            bucket="Out of Office",
            reasoning="Automated out-of-office message detected.",
            should_stop=False,
            should_opt_out=False,
        ).model_dump()

    if any(k in lower for k in ("not interested", "no thanks", "decline", "pass for now", "happy in current")):
        return ReplyClassification(
            bucket="Not Interested",
            reasoning="Candidate declined the opportunity.",
            should_stop=True,
            should_opt_out=False,
        ).model_dump()

    if any(k in lower for k in ("ctc", "salary", "rate", "budget", "compensation", "notice", "joining", "pay")):
        return ReplyClassification(
            bucket="Rate/Notice Question",
            reasoning="Candidate asked about compensation/CTC or notice period.",
            should_stop=True,
            should_opt_out=False,
        ).model_dump()

    return ReplyClassification(
        bucket="Interested",
        reasoning="Positive / exploratory reply from candidate; stop automated sequence for human handoff.",
        should_stop=True,
        should_opt_out=False,
    ).model_dump()


class AutonomousReply(BaseModel):
    action: Literal["send_reply", "human_takeover", "reschedule"]
    reply_body: str = ""
    followup_after: str | None = None
    reason: str = ""


def extract_return_date(email_body: str) -> str | None:
    """Best-effort extraction of an Out-of-Office return date as text."""
    patterns = [
        r"(?:return(?:ing)?|back)\s+(?:on|by|after)\s+([A-Za-z0-9 ,/\-]+)",
        r"until\s+([A-Za-z0-9 ,/\-]+)",
    ]
    for pat in patterns:
        m = re.search(pat, email_body, re.IGNORECASE)
        if m:
            return m.group(1).strip(" .,;\n")[:40]
    return None


def parse_candidate_slot(email_body: str) -> dict[str, Any] | None:
    """Parse a proposed interview call time from a candidate reply (e.g. 'Tomorrow at 3 PM IST')."""
    from datetime import datetime, timedelta, timezone

    if is_gemini_configured():
        try:
            client = _get_genai_client()
            model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            now_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).isoformat()
            resp = client.models.generate_content(
                model=model,
                contents=(
                    f"Current IST time: {now_ist}. "
                    "If the candidate proposes a specific meeting day & time in their reply, "
                    "return JSON {\"has_slot\": true, \"iso_ist\": \"YYYY-MM-DDTHH:MM:00+05:30\", \"label\": \"...\"}. "
                    "Otherwise return {\"has_slot\": false}.\n\n"
                    f"Reply:\n{email_body}"
                ),
                config={"response_mime_type": "application/json"},
            )
            data = json.loads(resp.text)
            if data.get("has_slot") and data.get("iso_ist"):
                return {"iso_start": data["iso_ist"], "label": data.get("label", data["iso_ist"])}
        except Exception as exc:
            print(f"[agent] Gemini parse_candidate_slot failed, using fallback: {exc}")

    # Deterministic IST time parser
    lower = email_body.lower()
    tm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lower)
    if not tm:
        return None
    hour = int(tm.group(1))
    minute = int(tm.group(2) or "0")
    ampm = tm.group(3)
    if ampm == "pm" and hour != 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None

    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist)
    if "tomorrow" in lower:
        day = now_ist.date() + timedelta(days=1)
    elif "today" in lower:
        day = now_ist.date()
    else:
        day = now_ist.date() + timedelta(days=1)
        if day.weekday() >= 5:  # skip weekend -> Monday
            day = day + timedelta(days=7 - day.weekday())

    start_dt = datetime(day.year, day.month, day.day, hour, minute, tzinfo=ist)
    return {
        "iso_start": start_dt.isoformat(),
        "label": start_dt.strftime("%a %d %b, %I:%M %p IST"),
    }


def _contains_forbidden_promises(text: str) -> bool:
    """Guard against LLM inventing CTC bands, buyout promises, or confidential fees."""
    lower = text.lower()
    forbidden = ("lpa", "lakhs", "₹", "rs.", "ctc is", "salary is", "budget is", "buyout guaranteed")
    return any(tok in lower for tok in forbidden)


def generate_autonomous_reply(
    bucket: str,
    req_facts: dict[str, Any],
    candidate_name: str,
    inbound_body: str,
) -> dict[str, Any]:
    """Generate a strictly grounded, policy-bounded autonomous reply.

    Rules enforced OUTSIDE the prompt:
    - Rate/Notice Question -> ALWAYS human_takeover (AI never negotiates CTC/buyouts/client names)
    - Out of Office -> ALWAYS reschedule (no email sent)
    - Unsubscribe/STOP -> single removal confirmation, zero follow-up questions
    - Interested / Not Interested -> grounded ONLY in approved req_facts
    """
    first_name = (candidate_name or "there").split()[0]
    role = req_facts.get("role_title", "the role")
    req_id = req_facts.get("req_id", "")
    location = req_facts.get("location", "Bengaluru")
    work_mode = req_facts.get("work_mode", "Hybrid")
    notice_ceiling = req_facts.get("notice_ceiling", 30)

    # Hard boundaries enforced outside LLM prompt
    if bucket == "Rate/Notice Question":
        return AutonomousReply(
            action="human_takeover",
            reason="Compensation, notice buyout, or client-specific question requires human recruiter takeover.",
        ).model_dump()

    if bucket == "Out of Office":
        ret = extract_return_date(inbound_body)
        return AutonomousReply(
            action="reschedule",
            followup_after=ret or "After OOO return",
            reason=f"Out of Office detected (return: {ret or 'unspecified'}). Follow-up paused silently.",
        ).model_dump()

    if bucket == "Unsubscribe/STOP":
        return AutonomousReply(
            action="send_reply",
            reply_body=(
                f"Hi {first_name},\n\n"
                "You have been unsubscribed from future recruiting outreach from Infosight Consulting. "
                "We will not send any further messages regarding this role.\n\n"
                "Best regards,\nInfosight RMG & Recruiting Agent"
            ),
            reason="Single opt-out confirmation sent; email added to global opt_outs.",
        ).model_dump()

    # Try Gemini ONLY for Interested / Not Interested, strictly grounded in approved req_facts
    if is_gemini_configured() and bucket in {"Interested", "Not Interested"}:
        try:
            client = _get_genai_client()
            model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            safe_facts = {
                "req_id": req_id,
                "role_title": role,
                "location": location,
                "work_mode": work_mode,
                "notice_ceiling_days": notice_ceiling,
            }
            if bucket == "Interested":
                task = (
                    "Thank the candidate briefly, confirm the location and work mode from APPROVED_FACTS, "
                    "and ask 2 concise screening questions: (1) availability for a 20-minute screening call "
                    "tomorrow between 11 AM-4 PM IST, and (2) current notice period."
                )
            else:
                task = (
                    "Write a polite, low-pressure 2-sentence close-the-loop reply thanking them and asking "
                    "if we may keep their profile on file for future matching tech roles."
                )
            resp = client.models.generate_content(
                model=model,
                contents=(
                    f"You are Infosight Consulting's recruiting assistant. {task}\n"
                    "STRICT RULES: Use ONLY APPROVED_FACTS. NEVER mention or invent salary, CTC, buyouts, "
                    "bill rates, or client names. Sign off as 'Infosight RMG & Recruiting Agent'.\n\n"
                    f"APPROVED_FACTS:\n{json.dumps(safe_facts)}\n\n"
                    f"CANDIDATE_FIRST_NAME: {first_name}\n"
                    f"CANDIDATE_REPLY:\n{inbound_body}"
                ),
            )
            text = (resp.text or "").strip()
            if text and not _contains_forbidden_promises(text):
                return AutonomousReply(
                    action="send_reply",
                    reply_body=text,
                    reason=f"Grounded Gemini autonomous reply generated for '{bucket}'.",
                ).model_dump()
        except Exception as exc:
            print(f"[agent] Gemini autonomous reply failed, using grounded template: {exc}")

    # Deterministic grounded fallbacks (zero hallucination risk)
    if bucket == "Interested":
        return AutonomousReply(
            action="send_reply",
            reply_body=(
                f"Hi {first_name},\n\n"
                f"Thanks for getting back to us about the {role} ({req_id}) opportunity — "
                f"the role is based in {location} ({work_mode}).\n\n"
                "To help us schedule next steps, could you quickly confirm:\n"
                "1. Are you available for a 20-minute screening call tomorrow between 11 AM–4 PM IST?\n"
                f"2. What is your current notice period (our target is up to {notice_ceiling} days)?\n\n"
                "Best regards,\nInfosight RMG & Recruiting Agent"
            ),
            reason="Grounded screening reply for Interested candidate.",
        ).model_dump()

    # Not Interested
    return AutonomousReply(
        action="send_reply",
        reply_body=(
            f"Hi {first_name},\n\n"
            f"Thanks for letting us know about the {role} ({req_id}) role — completely understand! "
            "Should we keep your profile on file for future AI/tech roles that better match your preferences?\n\n"
            "Best regards,\nInfosight RMG & Recruiting Agent"
        ),
        reason="Polite close-the-loop reply for Not Interested candidate.",
    ).model_dump()


class PipelineState(TypedDict, total=False):
    raw_jd: str
    target_count: int
    jd_json: dict[str, Any]
    cv_items: list[dict[str, Any]]
    scored_results: list[dict[str, Any]]
    duplicates_skipped: int
    gap_count: int
    status: str


def run_intake_pipeline(
    raw_jd: str,
    target_count: int,
    list_cvs_fn,
    existing_hashes: set[str],
) -> PipelineState:
    """Execute the 5-stage intake & matching pipeline.

    Uses LangGraph's StateGraph if installed; otherwise executes the exact same
    stateful nodes sequentially.
    """

    def node_parse_jd(state: PipelineState) -> PipelineState:
        return {**state, "jd_json": parse_jd(state["raw_jd"])}

    def node_scout_drive(state: PipelineState) -> PipelineState:
        return {**state, "cv_items": list_cvs_fn()}

    def node_dedupe_and_score(state: PipelineState) -> PipelineState:
        seen_hashes = set(existing_hashes)
        duplicates = 0
        scored: list[dict[str, Any]] = []
        for item in state.get("cv_items", []):
            h = item["cv_hash"]
            if h in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(h)
            parsed = parse_and_score_cv(state["jd_json"], item["text"])
            # Tier classification: Tier 1 (>=70 & no location/notice risk), Tier 2 (50-69 or minor risk)
            if parsed["match_score"] >= 70 and not any(
                "mismatch" in rf.lower() or "exceeds ceiling" in rf.lower()
                for rf in parsed["risk_flags"]
            ):
                tier = "Tier 1"
            elif parsed["match_score"] >= 45:
                tier = "Tier 2"
            else:
                # Filter out poor/non-matching resumes rather than padding shortlist
                continue
            scored.append({"file": item, "parsed": parsed, "tier": tier})

        scored.sort(key=lambda x: (0 if x["tier"] == "Tier 1" else 1, -x["parsed"]["match_score"]))
        trimmed = scored[: state.get("target_count", 5)]
        gap = max(0, state.get("target_count", 5) - len(trimmed))
        status = "GAP_PENDING" if gap > 0 else "PENDING_REVIEW"
        return {
            **state,
            "scored_results": trimmed,
            "duplicates_skipped": duplicates,
            "gap_count": gap,
            "status": status,
        }

    initial: PipelineState = {"raw_jd": raw_jd, "target_count": target_count}

    try:
        from langgraph.graph import END, START, StateGraph  # type: ignore[import-not-found]

        graph = StateGraph(PipelineState)
        graph.add_node("parse_jd", node_parse_jd)
        graph.add_node("scout_drive", node_scout_drive)
        graph.add_node("dedupe_and_score", node_dedupe_and_score)
        graph.add_edge(START, "parse_jd")
        graph.add_edge("parse_jd", "scout_drive")
        graph.add_edge("scout_drive", "dedupe_and_score")
        graph.add_edge("dedupe_and_score", END)
        compiled = graph.compile()
        return compiled.invoke(initial)
    except Exception:
        state = node_parse_jd(initial)
        state = node_scout_drive(state)
        state = node_dedupe_and_score(state)
        return state
