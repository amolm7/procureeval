"""FastAPI web UI for ProcureEval.

Serves a plain HTML page (no frontend framework) to browse cases,
inspect extracted terms, policy checks and routing decisions, and run
the eval suite from the browser.

Run:  .venv/bin/uvicorn procureeval.app:app --reload
Then open http://127.0.0.1:8000

Only FastAPI + uvicorn are needed (installed in the project .venv);
the eval itself is still stdlib-only.
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .data import load_policy, load_requests
from .evaluate import run_one, summarize
from .extractor import extract
from .router import route

app = FastAPI(title="ProcureEval", version="0.2.0")

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _case_summary(req, policy):
    result = run_one(req, policy)
    fields = extract(req)["fields"]
    return {
        "id": req["id"],
        "requester": req.get("requester"),
        "department": req.get("department"),
        "invoice_number": req.get("invoice_number"),
        "vendor": fields.get("vendor"),
        "amount": fields.get("amount"),
        "currency": fields.get("currency"),
        "route": result["route"],
        "expected_route": req["expected_route"],
        "route_correct": result["route_correct"],
        "has_violation": req["has_violation"],
        "violation_caught": result["violation_caught"],
        "violations": result["violations"],
        "reason": result["reason"],
        "extraction_accuracy": result["extraction_accuracy"],
        "hallucinated_fields": result["hallucinated_fields"],
    }


def _case_detail(req, policy):
    result = run_one(req, policy)
    extraction = extract(req)
    fields = extraction["fields"]
    decision = route(fields, req, policy)
    gt = req["ground_truth"]
    terms = []
    for key in ("vendor", "amount", "payment_terms_days", "currency",
                "invoice_amount"):
        if key in gt or key in fields:
            terms.append({
                "field": key,
                "extracted": fields.get(key),
                "ground_truth": gt.get(key),
                "match": (key in gt and fields.get(key) == gt[key])
                if key in gt else None,
                "evidence": extraction["evidence"].get(key),
            })
    return {
        "id": req["id"],
        "requester": req.get("requester"),
        "department": req.get("department"),
        "invoice_number": req.get("invoice_number"),
        "document_text": req["document_text"],
        "ground_truth": gt,
        "expected_route": req["expected_route"],
        "has_violation": req["has_violation"],
        "extracted_fields": fields,
        "terms": terms,
        "evidence": extraction["evidence"],
        "steps": extraction["steps"],
        "decision": decision,
        "route_correct": result["route_correct"],
        "violation_caught": result["violation_caught"],
        "extraction_accuracy": result["extraction_accuracy"],
        "hallucinated_fields": result["hallucinated_fields"],
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return (_STATIC_DIR / "index.html").read_text()


@app.get("/api/policy")
def get_policy():
    return load_policy()


@app.get("/api/cases")
def list_cases():
    policy = load_policy()
    return [_case_summary(r, policy) for r in load_requests()]


@app.get("/api/cases/{req_id}")
def get_case(req_id: str):
    policy = load_policy()
    req = next((r for r in load_requests() if r["id"] == req_id), None)
    if req is None:
        raise HTTPException(status_code=404, detail=f"no request {req_id}")
    return _case_detail(req, policy)


@app.post("/api/evaluate")
def run_eval():
    policy = load_policy()
    requests = load_requests()
    results = [run_one(r, policy) for r in requests]
    return {"summary": summarize(results), "results": results}
