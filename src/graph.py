"""LangGraph stateful triage workflow with human-in-the-loop interrupt & checkpointing."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.chains import evaluate_against_rubric, extract_candidate_profile
from src.retrieval import RubricRetriever
from src.schemas import (
    CandidateProfile,
    CriterionEvaluation,
    HumanReviewInput,
    RubricPassage,
    TriageOutcome,
    TriageResponse,
)
from src.scoring import compute_weighted_score, decide_outcome


class TriageState(TypedDict, total=False):
    """State passed across LangGraph nodes."""

    thread_id: str
    rubric_id: str
    resume_text: str
    shortlist_threshold: float
    review_threshold: float
    strict_hard_blockers: bool
    profile: CandidateProfile
    citations: List[RubricPassage]
    criteria: List[CriterionEvaluation]
    uncertainties: List[str]
    weighted_score: float
    hard_blocker_triggered: bool
    outcome: TriageOutcome
    human_reviewer: Optional[str]
    human_notes: Optional[str]


class AuditLoggerProtocol:
    """Minimal protocol so graph can log decisions without circular imports."""

    def log(self, response: TriageResponse) -> None: ...


class TriageWorkflow:
    """Builds and runs the LangGraph state machine for candidate triage."""

    def __init__(self, retriever: RubricRetriever, audit_logger: Any) -> None:
        self.retriever = retriever
        self.audit_logger = audit_logger
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(TriageState)
        builder.add_node("extract_candidate", self._node_extract_candidate)
        builder.add_node("retrieve_rubric", self._node_retrieve_rubric)
        builder.add_node("evaluate_criteria", self._node_evaluate_criteria)
        builder.add_node("human_review", self._node_human_review)
        builder.add_node("log_audit", self._node_log_audit)

        builder.add_edge(START, "extract_candidate")
        builder.add_edge("extract_candidate", "retrieve_rubric")
        builder.add_edge("retrieve_rubric", "evaluate_criteria")
        builder.add_conditional_edges(
            "evaluate_criteria",
            self._route_after_evaluation,
            {
                "human_review": "human_review",
                "log_audit": "log_audit",
            },
        )
        builder.add_edge("human_review", "log_audit")
        builder.add_edge("log_audit", END)

        return builder.compile(checkpointer=self.checkpointer)

    async def _node_extract_candidate(self, state: TriageState) -> Dict[str, Any]:
        profile = await extract_candidate_profile(state["resume_text"])
        return {"profile": profile}

    async def _node_retrieve_rubric(self, state: TriageState) -> Dict[str, Any]:
        profile = state["profile"]
        query = (
            f"Requirements for {profile.summary} "
            f"Skills: {', '.join(profile.skills)} "
            f"Languages: {', '.join(profile.languages)}"
        )
        passages = self.retriever.retrieve(state["rubric_id"], query=query, top_k=4)
        return {"citations": passages}

    async def _node_evaluate_criteria(self, state: TriageState) -> Dict[str, Any]:
        eval_result = await evaluate_against_rubric(
            state["profile"], state.get("citations", [])
        )
        weighted_score, hard_blocker = compute_weighted_score(eval_result.criteria)
        uncertainties = list(eval_result.uncertainties)
        if hard_blocker and not state.get("strict_hard_blockers", True):
            uncertainties.append("A required item was flagged—left for human review.")
        outcome = decide_outcome(
            weighted_score=weighted_score,
            hard_blocker_triggered=hard_blocker,
            uncertainties=uncertainties,
            shortlist_threshold=state.get("shortlist_threshold", 80.0),
            review_threshold=state.get("review_threshold", 55.0),
            strict_hard_blockers=state.get("strict_hard_blockers", True),
        )
        return {
            "criteria": eval_result.criteria,
            "uncertainties": uncertainties,
            "weighted_score": weighted_score,
            "hard_blocker_triggered": hard_blocker,
            "outcome": outcome,
        }

    @staticmethod
    def _route_after_evaluation(state: TriageState) -> str:
        if state["outcome"] == TriageOutcome.PENDING_HUMAN_REVIEW:
            return "human_review"
        return "log_audit"

    async def _node_human_review(self, state: TriageState) -> Dict[str, Any]:
        """Pause graph execution until a human reviewer submits SHORTLIST or REJECT."""
        review_payload = interrupt(
            {
                "candidate_name": state["profile"].name,
                "weighted_score": state["weighted_score"],
                "uncertainties": state.get("uncertainties", []),
            }
        )
        return {
            "outcome": TriageOutcome(review_payload["decision"]),
            "human_reviewer": review_payload.get("reviewer", "hiring_lead"),
            "human_notes": review_payload.get("notes", ""),
        }

    async def _node_log_audit(self, state: TriageState) -> Dict[str, Any]:
        response = self._state_to_response(state)
        self.audit_logger.log(response)
        return {}

    async def start(
        self,
        thread_id: str,
        rubric_id: str,
        resume_text: str,
        shortlist_threshold: float = 80.0,
        review_threshold: float = 55.0,
        strict_hard_blockers: bool = True,
    ) -> TriageResponse:
        """Start a triage run; returns final decision or PENDING_HUMAN_REVIEW if interrupted."""
        config = {"configurable": {"thread_id": thread_id}}
        initial_state: TriageState = {
            "thread_id": thread_id,
            "rubric_id": rubric_id,
            "resume_text": resume_text,
            "shortlist_threshold": shortlist_threshold,
            "review_threshold": review_threshold,
            "strict_hard_blockers": strict_hard_blockers,
        }
        await self.graph.ainvoke(initial_state, config=config)
        snapshot = self.graph.get_state(config)
        return self._state_to_response(snapshot.values)

    async def resume_human_review(
        self, thread_id: str, review: HumanReviewInput
    ) -> TriageResponse:
        """Resume a paused human_review thread with the reviewer's final decision."""
        if review.decision not in {TriageOutcome.SHORTLIST, TriageOutcome.REJECT}:
            raise ValueError("Human decision must be SHORTLIST or REJECT.")
        config = {"configurable": {"thread_id": thread_id}}
        await self.graph.ainvoke(
            Command(
                resume={
                    "decision": review.decision.value,
                    "reviewer": review.reviewer,
                    "notes": review.notes,
                }
            ),
            config=config,
        )
        snapshot = self.graph.get_state(config)
        return self._state_to_response(snapshot.values)

    @staticmethod
    def _state_to_response(state: Dict[str, Any]) -> TriageResponse:
        profile: CandidateProfile = state["profile"]
        return TriageResponse(
            thread_id=state["thread_id"],
            rubric_id=state["rubric_id"],
            candidate_name=profile.name,
            outcome=state["outcome"],
            weighted_score=state["weighted_score"],
            hard_blocker_triggered=state["hard_blocker_triggered"],
            uncertainties=state.get("uncertainties", []),
            criteria=state.get("criteria", []),
            citations=state.get("citations", []),
            human_reviewer=state.get("human_reviewer"),
            human_notes=state.get("human_notes"),
        )
