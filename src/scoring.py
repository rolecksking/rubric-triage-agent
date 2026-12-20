"""Deterministic Python scoring and routing rules (never delegated to the LLM)."""

from __future__ import annotations

from typing import List, Tuple
from src.schemas import CriterionEvaluation, TriageOutcome

SHORTLIST_THRESHOLD = 80.0
REVIEW_THRESHOLD = 55.0


def compute_weighted_score(criteria: List[CriterionEvaluation]) -> Tuple[float, bool]:
    """Compute normalized 0-100 score and check if any hard blocker failed."""
    if not criteria:
        return 0.0, False

    hard_blocker_triggered = any(
        c.is_hard_blocker and c.met_score < 0.5 for c in criteria
    )
    total_weight = sum(c.weight for c in criteria)
    if total_weight <= 0:
        return 0.0, hard_blocker_triggered

    weighted_sum = sum(c.weight * c.met_score for c in criteria)
    normalized = round((weighted_sum / total_weight) * 100.0, 2)
    return normalized, hard_blocker_triggered


def decide_outcome(
    weighted_score: float,
    hard_blocker_triggered: bool,
    uncertainties: List[str],
    shortlist_threshold: float = SHORTLIST_THRESHOLD,
    review_threshold: float = REVIEW_THRESHOLD,
    strict_hard_blockers: bool = True,
) -> TriageOutcome:
    """Route candidate deterministically to SHORTLIST, PENDING_HUMAN_REVIEW, or REJECT."""
    if weighted_score < review_threshold:
        return TriageOutcome.REJECT

    if hard_blocker_triggered:
        return TriageOutcome.REJECT if strict_hard_blockers else TriageOutcome.PENDING_HUMAN_REVIEW

    if weighted_score >= shortlist_threshold and not uncertainties:
        return TriageOutcome.SHORTLIST

    return TriageOutcome.PENDING_HUMAN_REVIEW
