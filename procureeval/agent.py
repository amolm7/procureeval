"""LLM-based extractor (Claude) implementing the SAME interface as the
rule-based baseline in extractor.py.

``extract(request)`` returns ``{"fields", "evidence", "steps"}`` where
``fields`` carries vendor, amount, payment_terms_days, currency,
invoice_amount (when present) and contract_expired (bool) — the exact
field names and value formats the baseline uses, so the router and the
eval suite score both extractors identically.

The model is prompted to extract ONLY terms present in the document and
return strict JSON; anything it cannot find comes back as null — never
invented. A strict parse + validation layer (``parse_response``) rejects
malformed output and falls back to null fields rather than crashing, and
evidence spans must appear verbatim in the document or they are dropped.

Setup (no key is needed for the baseline; the LLM stage needs one):
  export ANTHROPIC_API_KEY=...        # from the Claude Builder Club credits
  export ANTHROPIC_MODEL=claude-sonnet-5-5   # default
  python -m procureeval.evaluate --agent llm       # LLM only
  python -m procureeval.evaluate --agent compare   # head-to-head vs baseline

No live API calls are made in tests: pass a fake ``client`` (or
monkeypatch ``LLMExtractor``) — see tests/test_agent.py.
"""
import json
import os
import re

DEFAULT_MODEL = "claude-sonnet-5-5"
VALID_CURRENCIES = {"USD", "EUR", "GBP"}

SYSTEM_PROMPT = """You extract procurement terms from a single purchase-request
document (a purchase request, vendor contract, or invoice). Extract ONLY
terms that are actually present in the document. Never invent, guess, or
infer a value that is not stated. If a term is not in the document, return
null for it.

Return ONLY a JSON object (no markdown fences, no commentary) with exactly
these keys:
{
  "vendor": string or null,            // vendor/company name, exactly as written
  "amount": number or null,            // the total contract/request amount; if an amendment supersedes the original amount, use the amended (latest) total
  "payment_terms_days": integer or null,  // e.g. "Net 30" -> 30, "payable within 45 days" -> 45
  "currency": "USD" | "EUR" | "GBP" or null,
  "invoice_amount": number or null,    // only if a separate invoice amount is stated
  "contract_expired": boolean,         // true if the document says the contract/agreement has ended — including oblique wording like "lapsed", "ran out", "no longer in effect"
  "evidence": {                        // for each non-null field, the EXACT span of document text the value came from (copy it verbatim); null if the field is null
    "vendor": string or null,
    "amount": string or null,
    "payment_terms_days": string or null,
    "currency": string or null,
    "invoice_amount": string or null,
    "contract_expired": string or null
  },
  "steps": [string, ...]               // 3-6 short reasoning steps you took
}

Rules:
- "amount" is the total the request is for. Prefer an explicit "Contract amount" / "Total amount"; if an amendment raises the total, the amended total wins. Ignore distractor amounts (e.g. a budget figure mentioned in passing) — they are not the amount.
- "contract_expired" is true only when the document states the agreement is over. Wording like "lapsed", "expired", "ended", "ran out" all count. A normal renewal or auto-renew clause does NOT count.
- Amounts may be written as "$4,200.00", "USD 12,500.00", "€3,200" or "£1,000" — return the plain number (e.g. 4200.0). Strip commas and currency symbols.
- Copy evidence spans exactly from the document. Do not paraphrase them.
"""

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _build_user_prompt(document_text):
    return (
        "Extract the procurement terms from this document. "
        "Return only the JSON object described in the system prompt.\n\n"
        f"Document:\n{document_text}"
    )


def _coerce_amount(value):
    """A model amount may be a number or a string like "$4,200.00" / "USD 12500"."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        cleaned = re.sub(r"^(USD|EUR|GBP|[$€£])\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*(USD|EUR|GBP)$", "", cleaned, flags=re.IGNORECASE)
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _coerce_int(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        m = re.search(r"(\d+)", value)
        return int(m.group(1)) if m else None
    return None


def _coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "expired", "lapsed"):
            return True
        if lowered in ("false", "no"):
            return False
    return None


def _null_result(steps):
    return {
        "fields": {
            "vendor": None,
            "amount": None,
            "payment_terms_days": None,
            "currency": None,
            "contract_expired": False,
        },
        "evidence": {
            "vendor": None,
            "amount": None,
            "payment_terms_days": None,
            "currency": None,
            "invoice_amount": None,
            "contract_expired": None,
        },
        "steps": steps,
    }


def parse_response(raw_text, document_text):
    """Strict JSON parse + validation of one model response.

    Returns {fields, evidence, steps} in the baseline interface shape.
    Malformed JSON, wrong types, or evidence spans that are not verbatim
    in the document fall back to null fields — never a crash, never a
    fabricated value passed off as extracted.
    """
    failure_steps = ["model response could not be parsed as valid JSON",
                     "fell back to null fields"]
    if not raw_text or not raw_text.strip():
        return _null_result(failure_steps)

    text = raw_text.strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return _null_result(failure_steps)
    if not isinstance(data, dict):
        return _null_result(failure_steps)

    vendor = data.get("vendor")
    if vendor is not None and not isinstance(vendor, str):
        vendor = None
    elif isinstance(vendor, str):
        vendor = vendor.strip() or None

    amount = _coerce_amount(data.get("amount"))
    terms = _coerce_int(data.get("payment_terms_days"))
    currency = data.get("currency")
    if currency is not None:
        currency = str(currency).strip().upper() or None
        if currency not in VALID_CURRENCIES:
            currency = None
    invoice_amount = _coerce_amount(data.get("invoice_amount"))
    expired = _coerce_bool(data.get("contract_expired"))
    if expired is None:
        expired = False

    # Evidence spans must appear verbatim in the document, or they are
    # dropped — an invented span is a hallucination, not evidence.
    raw_evidence = data.get("evidence")
    evidence = {"vendor": None, "amount": None, "payment_terms_days": None,
                "currency": None, "invoice_amount": None,
                "contract_expired": None}
    if isinstance(raw_evidence, dict):
        for key in evidence:
            span = raw_evidence.get(key)
            if isinstance(span, str) and span and span in document_text:
                evidence[key] = span

    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        steps = ["extracted terms via LLM; no reasoning steps returned"]
    else:
        steps = [str(s) for s in steps if isinstance(s, (str, int, float))][:8]
        if not steps:
            steps = ["extracted terms via LLM; no reasoning steps returned"]

    fields = {
        "vendor": vendor,
        "amount": amount,
        "payment_terms_days": terms,
        "currency": currency,
        "contract_expired": expired,
    }
    if invoice_amount is not None:
        fields["invoice_amount"] = invoice_amount
    return {"fields": fields, "evidence": evidence, "steps": steps}


class LLMExtractor:
    """Claude-backed extractor. ``client`` is injectable for tests; when
    omitted, an Anthropic client is built from ANTHROPIC_API_KEY."""

    def __init__(self, client=None, model=None, api_key=None):
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
        if client is not None:
            self.client = client
        else:
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Set it to your Claude API "
                    "key (e.g. from the Builder Club credits) or pass a "
                    "client= for testing: "
                    "export ANTHROPIC_API_KEY=sk-ant-...")
            import anthropic
            self.client = anthropic.Anthropic(api_key=key)

    def extract(self, request):
        """Same interface as extractor.extract: request dict (or a bare
        document string) -> {fields, evidence, steps}."""
        if isinstance(request, str):
            document_text = request
        else:
            document_text = request["document_text"]
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user",
                       "content": _build_user_prompt(document_text)}],
        )
        raw = "".join(
            block.text for block in response.content
            if getattr(block, "type", "text") == "text")
        result = parse_response(raw, document_text)
        result["steps"] = (
            [f"LLM extraction via {self.model}"] + result["steps"])
        return result


def extract(request, client=None):
    """Module-level convenience matching extractor.extract's signature."""
    return LLMExtractor(client=client).extract(request)
