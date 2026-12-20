"""Automated evaluation runner against the golden dataset."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

os.environ["USE_MOCK_LLM"] = "true"

from src.audit import AuditLogger
from src.graph import TriageWorkflow
from src.retrieval import RubricRetriever


async def run_evals() -> int:
    """Run all golden cases and report accuracy + any mismatches."""
    root = Path(__file__).resolve().parent.parent
    cases = json.loads((root / "evals" / "golden_cases.json").read_text(encoding="utf-8"))

    retriever = RubricRetriever()
    retriever.index_file("ai_engineer_v1", root / "data" / "sample_rubric.md")
    audit = AuditLogger(root / "data" / "eval_audit.db")
    workflow = TriageWorkflow(retriever, audit)

    passed = 0
    for case in cases:
        res = await workflow.start(
            thread_id=f"eval-{case['id']}",
            rubric_id="ai_engineer_v1",
            resume_text=case["resume_text"],
        )
        ok = res.outcome.value == case["expected_outcome"]
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {case['id']}: expected={case['expected_outcome']} "
            f"got={res.outcome.value} score={res.weighted_score}"
        )
        if ok:
            passed += 1

    total = len(cases)
    print(f"\nEval Summary: {passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_evals()))
