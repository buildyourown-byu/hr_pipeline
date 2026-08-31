"""
Hallucination-hardened news classification.

Three defenses in one function:
  1. schema bounds       — NewsAssessment (Pydantic) rejects out-of-range values
  2. verbatim grounding  — evidence_quote must literally appear in the article;
                           fabricated evidence is mechanically detectable
  3. safe fallback       — UNKNOWN / multiplier 1.0 = no effect. Never a guess.
Layer 0 (architecture): this is the ONLY place the LLM influences a number,
and even here it can only choose among bounded, validated options.
"""
from __future__ import annotations
from typing import Callable, Literal

from pydantic import BaseModel, Field

SYSTEM_NEWS = (
    "Classify the player's injury/availability status from the article. "
    "Respond ONLY with JSON: {\"player\": str, \"status\": ACTIVE|DTD|IL|UNKNOWN, "
    "\"severity_multiplier\": 0.5-1.0, \"evidence_quote\": str}. "
    "evidence_quote MUST be copied VERBATIM from the article. If the article "
    "does not mention the player, use status UNKNOWN and severity_multiplier 1.0."
)

STATUS_DEFAULT_MULT = {"ACTIVE": 1.0, "DTD": 0.85, "IL": 0.5, "UNKNOWN": 1.0}


class NewsAssessment(BaseModel):
    player: str
    status: Literal["ACTIVE", "DTD", "IL", "UNKNOWN"]
    severity_multiplier: float = Field(ge=0.5, le=1.0)
    evidence_quote: str = Field(min_length=10)


def safe_fallback(player: str) -> NewsAssessment:
    return NewsAssessment(player=player, status="UNKNOWN",
                          severity_multiplier=1.0, evidence_quote="(fallback)")


def classify_news(article: str, player: str, llm_call: Callable,
                  max_attempts: int = 2) -> NewsAssessment:
    for _ in range(max_attempts):
        try:
            raw = llm_call("extract", SYSTEM_NEWS, f"Player: {player}\n\n{article}")
            a = NewsAssessment.model_validate_json(raw["text"])
            if a.evidence_quote not in article:
                raise ValueError("evidence_quote not found verbatim in article")
            if a.status == "UNKNOWN" and a.severity_multiplier != 1.0:
                raise ValueError("UNKNOWN must carry multiplier 1.0")
            return a
        except Exception:
            continue
    return safe_fallback(player)
