"""Pluggable Naukri sourcing adapter (NAUKRI_MODE=mock | api).

Default is `mock` so no unauthorized scraping occurs. Once Infosight receives
an official API/ATS key from their Naukri Account Manager, set:
  NAUKRI_MODE=api
  NAUKRI_API_KEY=<official key>
  NAUKRI_API_BASE_URL=<official endpoint>
and implement the authenticated request inside `_fetch_from_official_api()`.
"""

from __future__ import annotations

import os
from typing import Any


class NaukriAdapter:
    def __init__(self, mode: str | None = None) -> None:
        self.mode = (mode or os.getenv("NAUKRI_MODE", "mock")).strip().lower()
        self.api_key = os.getenv("NAUKRI_API_KEY", "").strip()
        self.base_url = os.getenv("NAUKRI_API_BASE_URL", "").strip()

    def search_candidates(self, jd_json: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
        if self.mode == "api":
            if not self.api_key or not self.base_url:
                raise RuntimeError(
                    "NAUKRI_MODE=api requires NAUKRI_API_KEY and NAUKRI_API_BASE_URL."
                )
            return self._fetch_from_official_api(jd_json, limit=limit)
        return self._fetch_mock(jd_json, limit=limit)

    def _fetch_mock(self, jd_json: dict[str, Any], limit: int) -> list[dict[str, Any]]:
        role = jd_json.get("role_title", "AI Engineer")
        skills = jd_json.get("must_have_skills") or ["Python", "FastAPI", "RAG"]
        location = jd_json.get("location", "Bengaluru")
        sample = [
            {
                "source": "naukri_mock",
                "name": "Kabir Verma (Mock Resdex)",
                "email": "kabir.verma.mock@example.com",
                "phone": "+91-9845090001",
                "role_title": role,
                "skills": list(skills),
                "years_exp": 6,
                "notice_days": 30,
                "location": f"{location} (Hybrid)",
            },
            {
                "source": "naukri_mock",
                "name": "Neha Kulkarni (Mock Resdex)",
                "email": "neha.kulkarni.mock@example.com",
                "phone": "+91-9845090002",
                "role_title": role,
                "skills": list(skills[: max(1, len(skills) - 1)]),
                "years_exp": 5,
                "notice_days": 15,
                "location": f"{location} (Hybrid)",
            },
        ]
        return sample[:limit]

    def _fetch_from_official_api(self, jd_json: dict[str, Any], limit: int) -> list[dict[str, Any]]:
        raise NotImplementedError(
            "Plug in Infosight's official Naukri ATS/Resdex API response mapping once provided "
            "by your Naukri Account Manager."
        )
