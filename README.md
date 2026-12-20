# Rubric Triage Agent (`LangGraph` + `LlamaIndex` + `LangChain` + `FastAPI`)

An end-to-end, production-patterned AI candidate & rubric triage service where each framework handles what it does best:

- **LlamaIndex (`src/retrieval.py`)**: Chunks and indexes job rubric PDFs/Markdown using hybrid retrieval (vector similarity + BM25) with section citations.
- **LangChain (`src/chains.py`)**: Extracts structured `CandidateProfile` and `TriageEvaluationResult` objects via Pydantic schemas (Gemini by default, with deterministic offline fallback).
- **LangGraph (`src/graph.py`)**: Orchestrates the stateful workflow (`extract_candidate` -> `retrieve_rubric` -> `evaluate_criteria` -> conditional routing) with checkpointing and **human-in-the-loop `interrupt()`** pauses for borderline candidates.
- **Deterministic Python Scorer (`src/scoring.py`)**: Owns final weighted math and hard-blocker rules—never delegated to the LLM.
- **FastAPI + SQLite Audit Log (`src/api.py`, `src/audit.py`)**: Async API with persistent audit trail.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run offline tests & evals (no API key required):

```bash
pytest -v
python -m evals.run_evals
```

Run the API server:

```bash
copy .env.example .env
# Add GOOGLE_API_KEY to .env for live Gemini mode, or set USE_MOCK_LLM=true
uvicorn src.api:app --reload
```
