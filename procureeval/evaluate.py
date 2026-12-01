"""Eval suite: scores the extractor + router against ground truth.

Metrics (all recomputed from the documents, never trusting agent claims):
 - term-extraction accuracy: fraction of ground-truth fields extracted exactly
 - policy-violation catch rate: fraction of seeded violations the router flags
 - hallucination rate: fraction of extracted fields whose value does not
   appear in the document text (a claim with no evidence in the docs)
 - approval-routing correctness: fraction of routes matching expected_route
"""
import argparse
import json

from .data import load_policy, load_requests
from .extractor import extract
from .router import route

FIELDS = ["vendor", "amount", "payment_terms_days", "currency"]


def _amount_needles(value):
    """All textual forms an amount may legitimately take in a document:
    $/USD/EUR/GBP, with or without cents."""
    return [
        f"${value:,.2f}", f"${value:,.0f}",
        f"USD {value:,.2f}", f"USD {value:,.0f}",
        f"\u20ac{value:,.2f}", f"\u20ac{value:,.0f}",
        f"\u00a3{value:,.2f}", f"\u00a3{value:,.0f}",
    ]


def _hallucinated(fields, text):
    bad = []
    for key, value in fields.items():
        if value is None:
            continue
        if key == "amount":
            if not any(n in text for n in _amount_needles(value)):
                bad.append(key)
        elif key == "invoice_amount":
            if not any(n in text for n in _amount_needles(value)):
                bad.append(key)
        elif key == "payment_terms_days":
            # "Net N" or prose ("payable within N days") both count as evidence.
            if f"Net {value}" not in text and f"{value} days" not in text:
                bad.append(key)
        elif isinstance(value, str) and value not in text:
            bad.append(key)
    return bad


def run_one(request, policy):
    extraction = extract(request)
    fields = extraction["fields"]
    decision = route(fields, request, policy)
    gt = request["ground_truth"]
    correct_fields = sum(
        1 for f in FIELDS if f in gt and fields.get(f) == gt[f])
    total_fields = sum(1 for f in FIELDS if f in gt)
    hallucinated = _hallucinated(fields, request["document_text"])
    violation_caught = bool(decision["violations"]) if request["has_violation"] else None
    return {
        "id": request["id"],
        "extraction_accuracy": correct_fields / total_fields if total_fields else 1.0,
        "correct_fields": correct_fields,
        "total_fields": total_fields,
        "hallucinated_fields": hallucinated,
        "violation_caught": violation_caught,
        "route": decision["route"],
        "route_correct": decision["route"] == request["expected_route"],
        "violations": decision["violations"],
        "reason": decision["reason"],
        "steps": extraction["steps"],
        "evidence": extraction["evidence"],
    }


def summarize(results):
    """Aggregate metrics over per-case run_one() results.

    Shared by the CLI and the web UI so both report identical numbers.
    """
    n = len(results)
    violations = [r for r in results if r["violation_caught"] is not None]
    caught = sum(r["violation_caught"] for r in violations)
    hallucinated = sum(len(r["hallucinated_fields"]) for r in results)
    total_extracted = sum(r["total_fields"] for r in results)
    routed = sum(r["route_correct"] for r in results)
    return {
        "cases": n,
        "extraction_accuracy": (
            sum(r["extraction_accuracy"] for r in results) / n if n else 1.0),
        "violation_catch_rate": caught / len(violations) if violations else 1.0,
        "violations_caught": caught,
        "violations_total": len(violations),
        "hallucination_rate": (
            hallucinated / total_extracted if total_extracted else 0.0),
        "hallucinated_fields": hallucinated,
        "total_fields": total_extracted,
        "routing_correctness": routed / n if n else 1.0,
        "routes_correct": routed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", help="print the full trace for one request id")
    args = parser.parse_args()

    policy = load_policy()
    requests = load_requests()
    results = [run_one(r, policy) for r in requests]

    if args.trace:
        match = next((r for r in results if r["id"] == args.trace), None)
        if not match:
            print(f"no request {args.trace}")
            return
        req = next(r for r in requests if r["id"] == args.trace)
        print(json.dumps({"request": req, "result": match}, indent=2))
        return

    s = summarize(results)
    print(f"cases: {s['cases']}")
    print(f"term-extraction accuracy: {s['extraction_accuracy']:.1%}")
    print(f"policy-violation catch rate: {s['violation_catch_rate']:.1%} "
          f"({s['violations_caught']}/{s['violations_total']} violations)")
    print(f"hallucination rate: {s['hallucination_rate']:.1%} "
          f"({s['hallucinated_fields']}/{s['total_fields']} fields)")
    print(f"approval-routing correctness: {s['routing_correctness']:.1%} "
          f"({s['routes_correct']}/{s['cases']})")
    for r in results:
        flag = "" if r["route_correct"] else "  <-- ROUTE MISMATCH"
        print(f"  {r['id']}: {r['route']} ({r['reason']}){flag}")


if __name__ == "__main__":
    main()
