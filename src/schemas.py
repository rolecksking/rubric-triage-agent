"""Pydantic schemas for structured extraction, rubric citations, scoring, and audit logs."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class TriageOutcome(str, Enum):
    """Final or intermediate triage routing outcomes."""

    SHORTLIST = "SHORTLIST"
    PENDING_HUMAN_REVIEW = "PENDING_HUMAN_REVIEW"
    REJECT = "REJECT"


class CandidateProfile(BaseModel):
    """Structured candidate facts extracted from a raw resume."""

    name: str = Field(..., description="Candidate full name")
    location: str = Field(default="Unknown", description="City and country")
    years_ai_experience: float = Field(
        default=0.0, ge=0.0, description="Years of dedicated AI/ML engineering"
    )
    years_total_experience: float = Field(
        default=0.0, ge=0.0, description="Total relevant technical/product years"
    )
    skills: List[str] = Field(default_factory=list, description="Normalized technical skills")
    shipped_projects: List[str] = Field(
        default_factory=list, description="Production apps or notable projects"
    )
    languages: List[str] = Field(
        default_factory=lambda: ["English"], description="Spoken/written languages"
    )
    summary: str = Field(default="", description="Concise 1-2 sentence profile summary")


class RubricPassage(BaseModel):
    """A cited passage retrieved from the indexed job rubric via LlamaIndex."""

    rubric_id: str
    section: str
    text: str
    score: float = Field(default=0.0, ge=0.0)


class CriterionEvaluation(BaseModel):
    """Evaluation of a single job requirement against candidate evidence."""

    criterion: str = Field(..., description="Requirement name")
    category: str = Field(..., description="'must_have' or 'nice_to_have'")
    weight: float = Field(..., gt=0.0, le=1.0, description="Relative weight in scoring")
    met_score: float = Field(
        ..., ge=0.0, le=1.0, description="0.0 (missing) to 1.0 (fully met)"
    )
    is_hard_blocker: bool = Field(
        default=False, description="True if failing this criterion disqualifies candidate"
    )
    evidence: str = Field(..., description="Exact evidence from candidate resume")
    citation: str = Field(default="", description="Source rubric section")


class TriageEvaluationResult(BaseModel):
    """Structured LLM assessment of all criteria before deterministic scoring."""

    criteria: List[CriterionEvaluation] = Field(default_factory=list)
    uncertainties: List[str] = Field(
        default_factory=list,
        description="Ambiguities or missing info that may require human review",
    )
    rationale: str = Field(default="", description="Concise summary of fit")


class TriageRequest(BaseModel):
    """API request to triage a candidate against an indexed rubric."""

    rubric_id: str = Field(default="ai_engineer_v1")
    candidate_id: Optional[str] = None
    resume_text: str = Field(..., min_length=20)
    shortlist_threshold: float = Field(default=80.0, ge=0.0, le=100.0)
    review_threshold: float = Field(default=55.0, ge=0.0, le=100.0)
    strict_hard_blockers: bool = Field(default=True)


class HumanReviewInput(BaseModel):
    """Human reviewer decision used to resume a paused LangGraph thread."""

    decision: TriageOutcome = Field(
        ..., description="Must be SHORTLIST or REJECT"
    )
    reviewer: str = Field(default="hiring_lead")
    notes: str = Field(default="")


class TriageResponse(BaseModel):
    """API response returned after starting or resuming a triage workflow."""

    thread_id: str
    rubric_id: str
    candidate_name: str
    outcome: TriageOutcome
    weighted_score: float
    hard_blocker_triggered: bool
    uncertainties: List[str] = Field(default_factory=list)
    criteria: List[CriterionEvaluation] = Field(default_factory=list)
    citations: List[RubricPassage] = Field(default_factory=list)
    human_reviewer: Optional[str] = None
    human_notes: Optional[str] = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
