"""Async FastAPI service exposing LlamaIndex indexing, LangGraph triage, and audit logs."""

from __future__ import annotations

import io
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.audit import AuditLogger
from src.graph import TriageWorkflow
from src.retrieval import RubricRetriever
from src.schemas import HumanReviewInput, TriageRequest, TriageResponse

load_dotenv()


class RubricIndexRequest(BaseModel):
    """Payload to index a rubric from raw markdown/text."""

    rubric_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=20)


def _extract_upload_text(filename: str, raw_bytes: bytes) -> str:
    """Extract plain text from uploaded .pdf, .md, or .txt files."""
    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    return raw_bytes.decode("utf-8", errors="ignore").strip()


class AppContainer:
    """Holds shared retriever, audit logger, and LangGraph workflow."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved_db = db_path or os.getenv("AUDIT_DB_PATH", "data/audit.db")
        self.retriever = RubricRetriever()
        self.audit_logger = AuditLogger(resolved_db)
        self.workflow = TriageWorkflow(self.retriever, self.audit_logger)

        sample_rubric = Path("data/sample_rubric.md")
        if sample_rubric.exists():
            self.retriever.index_file("ai_engineer_v1", sample_rubric)


def create_app(db_path: str | Path | None = None) -> FastAPI:
    """Application factory for production and test isolation."""
    container = AppContainer(db_path=db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(
        title="Rubric Triage Agent",
        description="Candidate & Rubric Triage API powered by LlamaIndex, LangChain, LangGraph, and FastAPI.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.container = container

    ui_file = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    async def serve_ui() -> HTMLResponse:
        return HTMLResponse(ui_file.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> Dict[str, str]:
        from src.chains import _should_use_mock

        mode = "offline" if _should_use_mock() else "live_gemini"
        return {"status": "ok", "mode": mode}

    @app.post("/rubrics/index")
    async def index_rubric(req: RubricIndexRequest) -> Dict[str, Any]:
        chunks = container.retriever.index_markdown_or_text(req.rubric_id, req.content)
        return {"rubric_id": req.rubric_id, "chunks_indexed": chunks}

    @app.post("/rubrics/upload")
    async def upload_rubric(
        rubric_id: str = Form("custom_role"),
        file: UploadFile = File(...),
    ) -> Dict[str, Any]:
        raw_bytes = await file.read()
        text = _extract_upload_text(file.filename or "rubric.txt", raw_bytes)
        if len(text) < 20:
            raise HTTPException(status_code=400, detail="Uploaded job description is too short or unreadable.")
        chunks = container.retriever.index_markdown_or_text(rubric_id, text)
        return {"rubric_id": rubric_id, "filename": file.filename, "chunks_indexed": chunks}

    @app.post("/triage", response_model=TriageResponse)
    async def start_triage(req: TriageRequest) -> TriageResponse:
        if req.review_threshold > req.shortlist_threshold:
            raise HTTPException(
                status_code=400,
                detail="Minimum review percentage cannot exceed the auto-shortlist percentage.",
            )
        thread_id = req.candidate_id or str(uuid.uuid4())
        try:
            return await container.workflow.start(
                thread_id=thread_id,
                rubric_id=req.rubric_id,
                resume_text=req.resume_text,
                shortlist_threshold=req.shortlist_threshold,
                review_threshold=req.review_threshold,
                strict_hard_blockers=req.strict_hard_blockers,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/triage/upload")
    async def upload_resumes_batch(
        rubric_id: str = Form("ai_engineer_v1"),
        shortlist_threshold: float = Form(80.0),
        review_threshold: float = Form(55.0),
        strict_hard_blockers: bool = Form(True),
        files: List[UploadFile] = File(...),
    ) -> Dict[str, Any]:
        if review_threshold > shortlist_threshold:
            raise HTTPException(
                status_code=400,
                detail="Minimum review percentage cannot exceed the auto-shortlist percentage.",
            )
        results: List[TriageResponse] = []
        skipped: List[Dict[str, str]] = []
        for upload in files:
            raw_bytes = await upload.read()
            text = _extract_upload_text(upload.filename or "resume.txt", raw_bytes)
            if len(text) < 20:
                skipped.append({"filename": upload.filename or "unknown", "reason": "Empty or unreadable file"})
                continue
            try:
                res = await container.workflow.start(
                    thread_id=str(uuid.uuid4()),
                    rubric_id=rubric_id,
                    resume_text=text,
                    shortlist_threshold=shortlist_threshold,
                    review_threshold=review_threshold,
                    strict_hard_blockers=strict_hard_blockers,
                )
                results.append(res)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"results": [r.model_dump() for r in results], "skipped": skipped}

    @app.post("/triage/{thread_id}/review", response_model=TriageResponse)
    async def submit_human_review(
        thread_id: str, review: HumanReviewInput
    ) -> TriageResponse:
        try:
            return await container.workflow.resume_human_review(thread_id, review)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/audit")
    async def list_audit(limit: int = 50) -> List[Dict[str, Any]]:
        return container.audit_logger.list_entries(limit=limit)

    return app


app = create_app()
