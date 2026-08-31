from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional

Tier = Literal["INSANE", "ELITE", "FLY BALL", "LINE DRIVE"]

class Candidate(BaseModel):
    name: str = Field(min_length=2)
    dtp_tier: Tier
    bats: Literal["R", "L", "S"]
    market_odds: int
    expected_pa_override: Optional[float] = Field(default=None, gt=0, lt=7)
    opposing_pitcher_name: str
    opposing_pitcher_throws: Literal["R", "L"]
    opposing_pitcher_hr_per_pa_vs_lhb: float = Field(ge=0.005, le=0.10)
    opposing_pitcher_hr_per_pa_vs_rhb: float = Field(ge=0.005, le=0.10)
    park: str
    batting_order_slot: int = Field(ge=1, le=9)

    @field_validator("market_odds")
    @classmethod
    def sane_odds(cls, v: int) -> int:
        if not (-2000 <= v <= 5000) or v == 0:
            raise ValueError(f"implausible odds {v}")
        return v

class Projection(BaseModel):
    hitter: str
    dtp_tier: Tier
    p_home_run_final: float = Field(ge=0.0, le=0.60)   # >60% is a bug, not a bet
    market_odds: int
    edge_pct_points: float = Field(ge=-50, le=50)
    recommendation: Literal["BET", "PASS"]

class RunReport(BaseModel):
    date: str
    candidates: int
    projections: list[Projection]
    skipped: list[str]
    bets: int

    @field_validator("bets")
    @classmethod
    def bets_match(cls, v, info):
        n = sum(1 for p in info.data.get("projections", []) if p.recommendation == "BET")
        if v != n:
            raise ValueError(f"bets field {v} != actual BET count {n}")
        return v

class PipelineState(BaseModel):        # optional: LangGraph accepts Pydantic state
    candidates: list[Candidate] = []
    projections: list[Projection] = []
    logs: list[str] = []
    class Config:
        validate_assignment = True     # every node write validated