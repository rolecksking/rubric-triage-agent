"""LangChain structured extraction & rubric evaluation with deterministic offline fallback."""

from __future__ import annotations

import os
import re
from typing import List

from langchain_core.prompts import ChatPromptTemplate

from src.schemas import (
    CandidateProfile,
    CriterionEvaluation,
    RubricPassage,
    TriageEvaluationResult,
)

EXTRACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract factual candidate details from a resume into a strict schema. "
            "Never invent skills, years, or projects that are not explicitly stated.",
        ),
        ("human", "Resume text:\n{resume_text}"),
    ]
)

EVALUATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You evaluate a candidate profile against cited job rubric passages. "
            "Be strict and evidence-based. List any ambiguities or missing details under uncertainties.",
        ),
        (
            "human",
            "Candidate Profile:\n{profile_json}\n\n"
            "Retrieved Rubric Passages:\n{rubric_context}",
        ),
    ]
)


def _should_use_mock() -> bool:
    if os.getenv("USE_MOCK_LLM", "").lower() in {"1", "true", "yes"}:
        return True
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    return not api_key or api_key == "your-gemini-api-key-here"


def _get_gemini_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return ChatGoogleGenerativeAI(model=model_name, temperature=0.0)


async def extract_candidate_profile(resume_text: str) -> CandidateProfile:
    """Extract structured CandidateProfile using LangChain + Gemini or offline parser."""
    if _should_use_mock():
        return _mock_extract_candidate(resume_text)

    llm = _get_gemini_llm().with_structured_output(CandidateProfile)
    chain = EXTRACT_PROMPT | llm
    return await chain.ainvoke({"resume_text": resume_text})


async def evaluate_against_rubric(
    profile: CandidateProfile, passages: List[RubricPassage]
) -> TriageEvaluationResult:
    """Evaluate candidate against retrieved rubric passages using LangChain or offline scorer."""
    if _should_use_mock():
        return _mock_evaluate_candidate(profile, passages)

    rubric_context = "\n\n".join(
        f"[{p.section}] (score={p.score}):\n{p.text}" for p in passages
    )
    llm = _get_gemini_llm().with_structured_output(TriageEvaluationResult)
    chain = EVALUATE_PROMPT | llm
    return await chain.ainvoke(
        {
            "profile_json": profile.model_dump_json(indent=2),
            "rubric_context": rubric_context,
        }
    )


def _mock_extract_candidate(resume_text: str) -> CandidateProfile:
    """Deterministic parser for offline tests and evals (zero external API calls)."""
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    name = lines[0] if lines else "Unknown Candidate"

    lower = resume_text.lower()
    known_skills = [
        "Python",
        "FastAPI",
        "Pydantic",
        "Instructor",
        "LangChain",
        "LangGraph",
        "LlamaIndex",
        "RAG",
        "pgvector",
        "Qdrant",
        "Pinecone",
        "MCP",
        "vLLM",
        "LoRA",
        "Llama",
        "Qwen",
        "Gemini",
        "Claude",
        "TypeScript",
        "Next.js",
        "PostgreSQL",
        "pytest",
        "Docker",
        "Java",
        "Excel",
    ]
    skills = [s for s in known_skills if s.lower() in lower]

    ai_years_match = re.search(r"(\d+(?:\.\d+)?)\+?\s*years?\s*(?:of\s*)?(?:ai|ml|llm)", lower)
    total_years_match = re.search(r"(\d+(?:\.\d+)?)\+?\s*years?", lower)
    years_ai = float(ai_years_match.group(1)) if ai_years_match else (1.5 if "llm" in lower else 0.0)
    years_total = float(total_years_match.group(1)) if total_years_match else years_ai

    languages = ["English"]
    if "no english" in lower or "spanish only" in lower or "dutch only" in lower:
        languages = ["Spanish"] if "spanish" in lower else ["Dutch"]

    location = "Lagos, Nigeria" if "lagos" in lower or "nigeria" in lower else "Remote"
    projects = []
    for proj in ["Invoice Checker", "Teleprompter: Smart Voice", "Collab Docs", "PlumbQuote AI"]:
        if proj.lower() in lower:
            projects.append(proj)

    return CandidateProfile(
        name=name,
        location=location,
        years_ai_experience=years_ai,
        years_total_experience=years_total,
        skills=skills,
        shipped_projects=projects,
        languages=languages,
        summary=f"{name} ({location}) with skills in {', '.join(skills[:5]) or 'general software'}.",
    )


def _mock_evaluate_candidate(
    profile: CandidateProfile, passages: List[RubricPassage]
) -> TriageEvaluationResult:
    """Deterministic rubric evaluator for offline tests and golden evals."""
    skills_lower = {s.lower() for s in profile.skills}
    languages_lower = {lang.lower() for lang in profile.languages}
    citation = passages[0].section if passages else "Role Overview"

    english_ok = 1.0 if "english" in languages_lower else 0.0
    llm_guardrails = _overlap_score(
        skills_lower, {"pydantic", "instructor", "gemini", "claude", "langchain"}
    )
    python_backend = _overlap_score(
        skills_lower, {"python", "fastapi", "postgresql", "pytest", "docker"}
    )
    rag_score = _overlap_score(
        skills_lower, {"rag", "pgvector", "qdrant", "pinecone", "llamaindex"}
    )
    agent_score = _overlap_score(
        skills_lower, {"langgraph", "mcp", "langchain", "pydantic"}
    )
    serving_score = _overlap_score(
        skills_lower, {"vllm", "lora", "llama", "qwen"}
    )
    product_score = 1.0 if profile.shipped_projects else 0.3

    criteria = [
        CriterionEvaluation(
            criterion="English Fluency",
            category="must_have",
            weight=0.10,
            met_score=english_ok,
            is_hard_blocker=True,
            evidence=f"Languages: {', '.join(profile.languages)}",
            citation="Hard Blockers",
        ),
        CriterionEvaluation(
            criterion="Production LLM & Structured Outputs",
            category="must_have",
            weight=0.25,
            met_score=llm_guardrails,
            evidence=f"Matched skills: {', '.join(sorted(skills_lower & {'pydantic', 'instructor', 'gemini', 'claude', 'langchain'})) or 'none'}",
            citation=citation,
        ),
        CriterionEvaluation(
            criterion="Python & Backend APIs",
            category="must_have",
            weight=0.20,
            met_score=python_backend,
            evidence=f"Matched skills: {', '.join(sorted(skills_lower & {'python', 'fastapi', 'postgresql', 'pytest', 'docker'})) or 'none'}",
            citation=citation,
        ),
        CriterionEvaluation(
            criterion="RAG & Retrieval Systems",
            category="must_have",
            weight=0.15,
            met_score=rag_score,
            evidence=f"Matched skills: {', '.join(sorted(skills_lower & {'rag', 'pgvector', 'qdrant', 'pinecone', 'llamaindex'})) or 'none'}",
            citation=citation,
        ),
        CriterionEvaluation(
            criterion="Agentic Workflows & Evals",
            category="must_have",
            weight=0.15,
            met_score=agent_score,
            evidence=f"Matched skills: {', '.join(sorted(skills_lower & {'langgraph', 'mcp', 'langchain', 'pydantic'})) or 'none'}",
            citation=citation,
        ),
        CriterionEvaluation(
            criterion="Open-Weight Models & Serving",
            category="nice_to_have",
            weight=0.10,
            met_score=serving_score,
            evidence=f"Matched skills: {', '.join(sorted(skills_lower & {'vllm', 'lora', 'llama', 'qwen'})) or 'none'}",
            citation=citation,
        ),
        CriterionEvaluation(
            criterion="End-to-End Product Ownership",
            category="nice_to_have",
            weight=0.05,
            met_score=product_score,
            evidence=f"Shipped projects: {', '.join(profile.shipped_projects) or 'none listed'}",
            citation=citation,
        ),
    ]

    uncertainties: List[str] = []
    if 0.4 <= rag_score < 0.7:
        uncertainties.append("RAG depth unclear—verify vector DB or chunking experience.")
    if not profile.shipped_projects and llm_guardrails >= 0.5:
        uncertainties.append("No named production projects listed; verify shipped systems.")

    return TriageEvaluationResult(
        criteria=criteria,
        uncertainties=uncertainties,
        rationale="Evaluated candidate skills and shipped projects against indexed rubric criteria.",
    )


def _overlap_score(candidate_skills: set[str], target_skills: set[str]) -> float:
    hits = len(candidate_skills & target_skills)
    if hits >= 2:
        return 1.0
    if hits == 1:
        return 0.6
    return 0.0
