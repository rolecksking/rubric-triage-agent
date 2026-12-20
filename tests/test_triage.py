"""Offline pytest suite for LlamaIndex retrieval, scoring, LangGraph HITL, and FastAPI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["USE_MOCK_LLM"] = "true"

from src.api import create_app
from src.retrieval import RubricRetriever
from src.schemas import CriterionEvaluation, TriageOutcome
from src.scoring import compute_weighted_score, decide_outcome


def test_llamaindex_hybrid_retrieval_returns_citations() -> None:
    retriever = RubricRetriever()
    rubric_path = Path(__file__).resolve().parent.parent / "data" / "sample_rubric.md"
    chunks = retriever.index_file("ai_engineer_v1", rubric_path)
    assert chunks >= 3

    results = retriever.retrieve("ai_engineer_v1", "Pydantic guardrails FastAPI", top_k=3)
    assert len(results) > 0
    assert any(r.section for r in results)


def test_deterministic_scoring_and_hard_blocker() -> None:
    criteria = [
        CriterionEvaluation(
            criterion="English Fluency",
            category="must_have",
            weight=0.2,
            met_score=0.0,
            is_hard_blocker=True,
            evidence="Spanish only",
        ),
        CriterionEvaluation(
            criterion="Python",
            category="must_have",
            weight=0.8,
            met_score=1.0,
            evidence="Python + FastAPI",
        ),
    ]
    score, blocker = compute_weighted_score(criteria)
    assert score == 80.0
    assert blocker is True
    assert decide_outcome(score, blocker, []) == TriageOutcome.REJECT


def test_fastapi_shortlist_and_audit_log(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "test_audit.db")
    with TestClient(app) as client:
        resp = client.post(
            "/triage",
            json={
                "rubric_id": "ai_engineer_v1",
                "candidate_id": "cand-strong-1",
                "resume_text": (
                    "King Uzoma\nLagos, Nigeria\n"
                    "3 years AI engineering. Built Invoice Checker and Teleprompter: Smart Voice.\n"
                    "Skills: Python, FastAPI, Pydantic, Instructor, Gemini, LangChain, "
                    "LangGraph, LlamaIndex, RAG, pgvector, MCP, vLLM, LoRA, pytest."
                ),
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["outcome"] == "SHORTLIST"
        assert data["weighted_score"] >= 80.0
        assert len(data["citations"]) > 0

        audit = client.get("/audit").json()
        assert len(audit) == 1
        assert audit[0]["thread_id"] == "cand-strong-1"


def test_langgraph_human_in_the_loop_pause_and_resume(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "hitl_audit.db")
    with TestClient(app) as client:
        start_resp = client.post(
            "/triage",
            json={
                "rubric_id": "ai_engineer_v1",
                "candidate_id": "cand-borderline-1",
                "resume_text": (
                    "Adaeze Okafor\nLagos, Nigeria\n"
                    "2 years Python & LLM experience.\n"
                    "Skills: Python, FastAPI, Gemini, Pydantic, RAG, PostgreSQL, pytest."
                ),
            },
        )
        assert start_resp.status_code == 200
        paused = start_resp.json()
        assert paused["outcome"] == "PENDING_HUMAN_REVIEW"
        assert len(paused["uncertainties"]) > 0

        # Nothing logged to final audit until human review resolves
        assert client.get("/audit").json() == []

        resume_resp = client.post(
            "/triage/cand-borderline-1/review",
            json={
                "decision": "SHORTLIST",
                "reviewer": "tech_lead",
                "notes": "Strong Python & RAG fundamentals; advance to technical screen.",
            },
        )
        assert resume_resp.status_code == 200
        final = resume_resp.json()
        assert final["outcome"] == "SHORTLIST"
        assert final["human_reviewer"] == "tech_lead"

        audit = client.get("/audit").json()
        assert len(audit) == 1
        assert audit[0]["outcome"] == "SHORTLIST"


def test_web_ui_served_at_root(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "ui_audit.db")
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Candidate Screener" in resp.text
        assert "Screen Candidates" in resp.text


def test_batch_resume_and_rubric_file_upload(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "upload_audit.db")
    with TestClient(app) as client:
        rubric_resp = client.post(
            "/rubrics/upload",
            data={"rubric_id": "custom_role_1"},
            files={"file": ("job.txt", b"We need a Python FastAPI engineer with Pydantic and RAG.", "text/plain")},
        )
        assert rubric_resp.status_code == 200
        assert rubric_resp.json()["chunks_indexed"] >= 1

        batch_resp = client.post(
            "/triage/upload",
            data={"rubric_id": "custom_role_1"},
            files=[
                (
                    "files",
                    (
                        "strong.txt",
                        b"King Uzoma\nLagos, Nigeria\nBuilt Invoice Checker.\nSkills: Python, FastAPI, Pydantic, Instructor, Gemini, LangChain, LangGraph, LlamaIndex, RAG, pgvector, MCP, vLLM, pytest.",
                        "text/plain",
                    ),
                ),
                (
                    "files",
                    (
                        "reject.txt",
                        b"John Doe\nRemote\nSkills: Java, Excel.",
                        "text/plain",
                    ),
                ),
            ],
        )
        assert batch_resp.status_code == 200
        results = batch_resp.json()["results"]
        assert len(results) == 2
        assert results[0]["outcome"] == "SHORTLIST"
        assert results[1]["outcome"] == "REJECT"


def test_unrelated_custom_job_does_not_score_100(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "custom_job.db")
    with TestClient(app) as client:
        client.post(
            "/rubrics/index",
            json={
                "rubric_id": "nursing_role",
                "content": (
                    "Registered ICU Nurse\n"
                    "- Valid RN nursing license and BLS/ACLS certification required\n"
                    "- 5 years of critical care hospital bedside experience\n"
                    "- Administering IV medications and ventilator monitoring"
                ),
            },
        )
        resp = client.post(
            "/triage",
            json={
                "rubric_id": "nursing_role",
                "resume_text": (
                    "King Uzoma\nLagos, Nigeria\n"
                    "AI Engineer building LLM apps with Python, FastAPI, Pydantic, and vLLM."
                ),
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["outcome"] == "REJECT"
        assert data["weighted_score"] < 55.0


def test_custom_thresholds_and_non_strict_blocker_review(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "custom_rules.db")
    with TestClient(app) as client:
        # Candidate with ~75% score and no uncertainties becomes SHORTLIST if threshold is 70%
        resp_low_bar = client.post(
            "/triage",
            json={
                "rubric_id": "ai_engineer_v1",
                "resume_text": (
                    "Adaeze Okafor\nLagos, Nigeria\n"
                    "2 years Python & LLM experience.\n"
                    "Skills: Python, FastAPI, Gemini, Pydantic, RAG, pgvector, PostgreSQL, pytest.\n"
                    "Built Invoice Checker."
                ),
                "shortlist_threshold": 70.0,
                "review_threshold": 50.0,
            },
        )
        assert resp_low_bar.status_code == 200
        assert resp_low_bar.json()["outcome"] == "SHORTLIST"

        # Failed hard blocker pauses for human review when strict_hard_blockers=False
        resp_non_strict = client.post(
            "/triage",
            json={
                "rubric_id": "ai_engineer_v1",
                "resume_text": (
                    "Carlos Mendez\nMadrid\n4 years AI engineering. Spanish only, no English.\n"
                    "Skills: Python, FastAPI, Pydantic, Gemini, LangChain, LangGraph, LlamaIndex, RAG, pgvector, vLLM, Llama."
                ),
                "strict_hard_blockers": False,
            },
        )
        assert resp_non_strict.status_code == 200
        assert resp_non_strict.json()["outcome"] == "PENDING_HUMAN_REVIEW"
