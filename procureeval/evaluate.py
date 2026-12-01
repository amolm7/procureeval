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
import sys

from .data import load_policy, load_requests
from .extractor import extract as baseline_extract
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


def run_one(request, policy, extract_fn=None):
    """Score one request with the given extractor (baseline by default).

    ``extract_fn`` must follow the extractor interface: request dict ->
    {fields, evidence, steps}. The web UI calls run_one(req, policy),
    so the default stays the rule-based baseline.
    """
    extract = extract_fn or baseline_extract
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
        "fields": fields,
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


def _print_summary(label, summary):
    print(f"--- {label} ---")
    print(f"cases: {summary['cases']}")
    print(f"term-extraction accuracy: {summary['extraction_accuracy']:.1%}")
    print(f"policy-violation catch rate: {summary['violation_catch_rate']:.1%} "
          f"({summary['violations_caught']}/{summary['violations_total']} violations)")
    print(f"hallucination rate: {summary['hallucination_rate']:.1%} "
          f"({summary['hallucinated_fields']}/{summary['total_fields']} fields)")
    print(f"approval-routing correctness: {summary['routing_correctness']:.1%} "
          f"({summary['routes_correct']}/{summary['cases']})")


def _print_results(results):
    for r in results:
        flag = "" if r["route_correct"] else "  <-- ROUTE MISMATCH"
        print(f"  {r['id']}: {r['route']} ({r['reason']}){flag}")


def _get_extractor(agent):
    """Return (label, extract_fn) for --agent. Raises RuntimeError with a
    helpful message when the LLM stage has no API key."""
    if agent == "baseline":
        return "baseline (rule-based)", baseline_extract
    if agent == "llm":
        from .agent import LLMExtractor
        try:
            extractor = LLMExtractor()
        except RuntimeError as e:
            raise RuntimeError(str(e))
        return f"llm ({extractor.model})", extractor.extract
    raise ValueError(f"unknown agent {agent!r}")


def _compare(policy, requests):
    """Run baseline and LLM side by side; print a metric table plus
    per-case diffs. REQ-029 is the known baseline failure to watch."""
    base_label, base_fn = _get_extractor("baseline")
    llm_label, llm_fn = _get_extractor("llm")
    base_results = [run_one(r, policy, base_fn) for r in requests]
    llm_results = [run_one(r, policy, llm_fn) for r in requests]
    base, llm = summarize(base_results), summarize(llm_results)

    print(f"agent comparison ({len(requests)} cases)")
    print(f"{'metric':<32}{'baseline':>12}{'llm':>12}")
    for label, key in (
            ("term-extraction accuracy", "extraction_accuracy"),
            ("policy-violation catch rate", "violation_catch_rate"),
            ("hallucination rate", "hallucination_rate"),
            ("approval-routing correctness", "routing_correctness")):
        print(f"{label:<32}{base[key]:>11.1%}{llm[key]:>11.1%}")
    print()
    print("per-case diffs (route or extracted terms differ):")
    diff_fields = ["vendor", "amount", "payment_terms_days", "currency",
                   "contract_expired", "invoice_amount"]
    shown = 0
    for req, b, l in zip(requests, base_results, llm_results):
        base_fields = b["fields"]
        llm_fields = l["fields"]
        changed = [f for f in diff_fields
                   if base_fields.get(f) != llm_fields.get(f)]
        route_changed = b["route"] != l["route"]
        if not changed and not route_changed:
            continue
        shown += 1
        note = ""
        if req["id"] == "REQ-029":
            note = "  <-- known baseline failure: 'lapsed in February'"
        detail = []
        if route_changed:
            detail.append(f"route {b['route']} -> {l['route']}")
        for f in changed:
            detail.append(f"{f}: {base_fields.get(f)!r} -> {llm_fields.get(f)!r}")
        print(f"  {req['id']}: {'; '.join(detail)}{note}")
        print(f"    baseline correct: {b['route_correct']}, "
              f"llm correct: {l['route_correct']}")
    if not shown:
        print("  (no diffs — the two agents agree on every case)")
    print()
    _print_summary(base_label, base)
    print()
    _print_summary(llm_label, llm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", help="print the full trace for one request id")
    parser.add_argument("--agent", choices=["baseline", "llm", "compare"],
                        default="baseline",
                        help="which extractor to score: rule-based baseline "
                             "(default), the LLM agent, or both head-to-head")
    args = parser.parse_args()

    policy = load_policy()
    requests = load_requests()

    if args.agent == "compare":
        try:
            _compare(policy, requests)
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        return

    try:
        label, extract_fn = _get_extractor(args.agent)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    results = [run_one(r, policy, extract_fn) for r in requests]

    if args.trace:
        match = next((r for r in results if r["id"] == args.trace), None)
        if not match:
            print(f"no request {args.trace}")
            return
        req = next(r for r in requests if r["id"] == args.trace)
        print(json.dumps({"request": req, "result": match}, indent=2))
        return

    _print_summary(label, summarize(results))
    _print_results(results)


if __name__ == "__main__":
    main()
