# ProcureEval

A procurement-intake agent demo aimed at **Zip** — the AI platform for
enterprise procurement (intake-to-pay orchestration; agents review documents,
check policy, and route approvals inside customer controls).

Why Zip first: of the three projects Amol was offered on Dec 1, 2026, Zip is
the only one with a **live Summer 2027 SWE Intern posting** — $56–$60/hr,
San Francisco (hybrid), May–Aug or Jun–Sep 2027, graduating Dec 2027–Jun 2028
(Amol's May 2028 fits exactly). BuiltIn mirror:
https://builtin.com/job/software-engineer-intern-summer-2027/10863160
— the saved Ashby link now resolves to Zip's new-grad role, not the intern
posting, so use BuiltIn until a fresh Ashby ID surfaces. No public hiring
email exists for Zip; the route is apply via the posting + a LinkedIn note to
a founder (Rujul Zaparde, CEO, or Lu Cheng, CTO).

## What it does

1. **Mock procurement dataset** — 30 synthetic purchase requests, vendor
   contracts, and invoices in `data/requests.json`, each with ground truth.
   The first 12 are structured; REQ-013–REQ-022 are messier free-text
   documents (email/prose contracts, distractor amounts, missing fields,
   a typo'd vendor, terms written as "payable within 45 days"); REQ-023–
   REQ-030 are policy edge cases (duplicate invoice numbers, EUR currency
   mismatch, expired contracts, partial approval, watchlist vs blocked
   vendors).
2. **Agent (two stages)** — an extractor pulls key terms (vendor, amount,
   payment terms, currency) from each document, then a router checks the
   request against `data/policy.json` (spend limits, approved/watchlist/
   blocked vendors, required approvals) and routes it to **approve /
   escalate / reject**. The current extractor is a deterministic rule-based
   baseline (regex over the document text) so the eval harness runs with
   **no API key**. The LLM agent stage (Claude Sonnet 5.5, via the Builder
   Club credits) lives in `procureeval/agent.py` behind the same interface
   — run it with `python -m procureeval.evaluate --agent llm` once
   `ANTHROPIC_API_KEY` is set, or `--agent compare` for a head-to-head
   table. First live run Dec 1, 2026 (30 cases, Sonnet 5.5): extraction
   100.0% (baseline 98.3%), violation catch 94.4% (same), hallucination
   0.0% (same), routing 96.7% (same) — the LLM fixes the known baseline
   failure REQ-029 ("lapsed in February" → escalate) but misses REQ-018,
   where finding the vendor in prose flips the route to approve. The
   router's rules are R1–R12 (see `data/policy.json`).
3. **Eval suite** — `python -m procureeval.evaluate` scores, against ground
   truth: term-extraction accuracy, policy-violation catch rate, hallucination
   rate (claims not present in the documents), and approval-routing
   correctness. Per-request traces print the agent's steps, evidence, and
   decision.
4. **Trace view** — `python -m procureeval.evaluate --trace REQ-004` prints
   one request's full trace.
5. **Web UI** — FastAPI app (`procureeval/app.py`) + plain HTML/JS page:
   browse all cases, inspect each case's document, extracted terms vs
   ground truth, policy checks, and routing decision, and re-run the eval
   suite from the browser.

## Run it

```bash
cd procureeval
python -m procureeval.evaluate            # full eval, 30 cases (baseline)
python -m procureeval.evaluate --trace REQ-029
python -m unittest discover -s tests -v   # 34 tests (router, extractor, agent)

# LLM agent stage (needs ANTHROPIC_API_KEY set; see agent.py)
export ANTHROPIC_API_KEY=sk-ant-...
python -m procureeval.evaluate --agent llm       # LLM extractor only
python -m procureeval.evaluate --agent compare   # baseline vs LLM, side by side

# Web UI (FastAPI + uvicorn live in the project .venv)
.venv/bin/uvicorn procureeval.app:app --reload
# open http://127.0.0.1:8000
```

The core eval is stdlib-only. The web UI needs FastAPI + uvicorn, installed
in `.venv` (`python -m venv .venv && .venv/bin/pip install fastapi uvicorn`).
API: `GET /api/cases`, `GET /api/cases/{id}`, `GET /api/policy`,
`POST /api/evaluate`.

## Current baseline (30 cases, verified Dec 1, 2026)

- Term-extraction accuracy: **98.3%** (117/119 fields) — misses are
  REQ-018 (vendor appears only in prose, no "Vendor:" field) and REQ-021
  (an amendment supersedes the contract amount).
- Policy-violation catch rate: **94.4%** (17/18 violations).
- Hallucination rate: **0.0%** (0/119 fields).
- Approval-routing correctness: **96.7%** (29/30) — the single miss is
  **REQ-029**, the documented baseline failure: the agreement "lapsed in
  February" is phrased obliquely, and the rule-based extractor only
  recognises explicit "expired" wording, so it auto-approves a request
  that should escalate. That case is the target the LLM agent stage has
  to beat — the honest-scoring point of the harness.

## Roadmap

- [x] Expand dataset from 12 to ~30 cases, with messier free-text contracts
      and invoices (typos, conflicting amounts, net-terms buried in prose).
- [x] LLM agent stage in `procureeval/agent.py` (Claude, Sonnet 5.5 by
      default, overridable via `ANTHROPIC_MODEL`), same `extract()` /
      `route()` interface, scored head-to-head vs. baseline via
      `python -m procureeval.evaluate --agent {llm,compare}`. Built
      Dec 1, 2026 and run live the same day: extraction 100.0% vs.
      baseline 98.3%, routing tied 96.7% (LLM fixes REQ-029, misses
      REQ-018). Set `ANTHROPIC_API_KEY` to run it.
- [x] FastAPI + simple web UI: browse requests, answers, scores, traces.
- [ ] GitHub repo `amolm7/procureeval` — needs Amol's one-time `gh auth login`;
      `gh` is installed on this machine but not logged in (checked Dec 1).
- [ ] Claude Code CLI setup — needs Amol's Claude login in a browser; the
      Builder Club Pro gift code / $25 API credits window ends ~Dec 2, 2026,
      so check Anthropic billing before redeeming blindly (it won't stack on
      an existing premium subscription).

## Design notes (from the Zetheta playbook)

- Ground truth lives in the dataset, never in the agent's prompt: the eval
  recomputes scores from the documents, it doesn't trust the agent's claims.
- A claimed proof/term the documents don't support counts as a hallucination,
  loudly — same honest-scoring rule as the other project harnesses.
- Every routing decision cites the exact policy rule and document span it
  relied on, so a reviewer can audit it without re-running the agent.
