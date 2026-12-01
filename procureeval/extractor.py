"""Rule-based baseline extractor.

Parses vendor, amount, payment terms and currency out of a request's
document text with regex. Deterministic, no API key — this is the baseline
the LLM agent stage (procureeval/agent.py, to be added) is scored against.
Every extracted field records the exact span it came from, so the eval can
check hallucinations: a field whose value does not appear in the document.

Interface (kept stable for the LLM stage): ``extract(request)`` returns
``{"fields", "evidence", "steps"}``. ``fields`` carries vendor, amount,
payment_terms_days, currency, invoice_amount (when present) and
contract_expired (bool). The LLM agent must return the same shape.

Known limits (documented, not hidden): amounts are matched on currency
symbols/codes ($, USD, EUR/€, GBP/£) with optional cents; payment terms
are matched on "Net N" or prose like "payable within N days"; contract
expiry is matched only on explicit "expired" phrasing — oblique wording
like "the agreement lapsed" is missed (see REQ-029), which is exactly the
kind of case the LLM stage is meant to beat the baseline on.
"""
import re

AMOUNT_RE = re.compile(r"(?:\$|USD\s*|€|£)([\d,]+(?:\.\d{2})?)")
CONTRACT_AMOUNT_RE = re.compile(
    r"Contract amount: (?:\$|USD\s*|€|£)([\d,]+(?:\.\d{2})?)")
INVOICE_AMOUNT_RE = re.compile(
    r"Invoice amount: (?:\$|USD\s*|€|£)([\d,]+(?:\.\d{2})?)")
TERMS_RE = re.compile(r"Net (\d+)", re.IGNORECASE)
TERMS_PROSE_RE = re.compile(
    r"pay\w*\s+(?:within|in)\s+(\d+)\s+days", re.IGNORECASE)
VENDOR_RE = re.compile(r"Vendor: ([A-Za-z ]+?)[\.\,]")
EXPIRED_RE = re.compile(r"(contract|agreement|msa)\s+expired", re.IGNORECASE)


def _money(text):
    m = AMOUNT_RE.search(text)
    return float(m.group(1).replace(",", "")) if m else None


def _currency(text):
    if "€" in text or "EUR" in text:
        return "EUR"
    if "£" in text or "GBP" in text:
        return "GBP"
    if "USD" in text or "$" in text:
        return "USD"
    return None


def extract(request):
    """Return {fields, evidence} for one request dict."""
    text = request["document_text"]
    vendor_m = VENDOR_RE.search(text)
    terms_m = TERMS_RE.search(text) or TERMS_PROSE_RE.search(text)
    contract_m = CONTRACT_AMOUNT_RE.search(text)
    invoice_m = INVOICE_AMOUNT_RE.search(text)
    amount_m = contract_m or AMOUNT_RE.search(text)

    fields = {
        "vendor": vendor_m.group(1).strip() if vendor_m else None,
        "amount": float(contract_m.group(1).replace(",", ""))
        if contract_m
        else _money(text),
        "payment_terms_days": int(terms_m.group(1)) if terms_m else None,
        "currency": _currency(text),
        "contract_expired": bool(EXPIRED_RE.search(text)),
    }
    if invoice_m:
        fields["invoice_amount"] = float(invoice_m.group(1).replace(",", ""))
    evidence = {
        "vendor": vendor_m.group(0) if vendor_m else None,
        "amount": amount_m.group(0) if amount_m else None,
        "payment_terms_days": terms_m.group(0) if terms_m else None,
    }
    return {"fields": fields, "evidence": evidence, "steps": [
        "read document text",
        "extract vendor via 'Vendor:' field",
        "extract amount (contract amount preferred over invoice amount)",
        "extract payment terms via 'Net N' or prose ('payable within N days')",
        "detect currency ($/USD, EUR, GBP) and explicit contract expiry",
    ]}
