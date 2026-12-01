"""Policy router: approve / escalate / reject from extracted terms + policy.

Rules (see data/policy.json):
 R1 amount <= auto_approve_limit, approved vendor, terms <= Net 30 -> approve.
    Amount or vendor that cannot be determined -> escalate for human review.
 R2 amount in (auto_approve, escalate] , approved vendor, terms ok -> escalate
 R3 amount > escalate_limit -> escalate (finance)
 R4 vendor blocked or not approved -> reject (blocked) / escalate (unknown).
    Vendor that cannot be determined -> escalate.
 R5 terms > max_payment_terms_days -> violation, escalate
 R6 amount > security-review threshold without a review on file -> violation
 R7 invoice amount != contract amount -> violation, escalate
 R8 vendor on the watchlist (approved but under review) -> violation, escalate
 R9 duplicate invoice number (request metadata: duplicate_invoice) -> violation
 R10 currency other than the policy currency -> violation, escalate
 R11 contract expired -> violation, escalate
 R12 requested amount exceeds the pre-approved amount (request metadata:
     approved_amount) -> violation, escalate

Note on R9/R12 metadata: duplicate_invoice and approved_amount are
dataset-level signals — in production they would come from the invoice
ledger / finance system. The LLM agent stage is expected to extract the
same signals from the documents; until then the router reads them from
the request record, exactly as it already does for security_review_on_file.
"""


def route(fields, request, policy):
    violations = []
    vendor = fields.get("vendor")
    amount = fields.get("amount")
    terms = fields.get("payment_terms_days") or 0

    if vendor is None:
        violations.append(("R4", "vendor could not be determined from "
                                  "the documents"))
        return {"route": "escalate", "violations": violations,
                "reason": "vendor could not be determined"}
    if amount is None:
        violations.append(("R1", "amount could not be determined from "
                                  "the documents"))
        return {"route": "escalate", "violations": violations,
                "reason": "amount could not be determined"}

    if vendor in policy.get("blocked_vendors", []):
        violations.append(("R4", f"vendor {vendor} is blocked"))
        return {"route": "reject", "violations": violations,
                "reason": "blocked vendor"}
    if vendor not in policy.get("approved_vendors", []):
        violations.append(("R4", f"vendor {vendor} is not on the approved list"))
        return {"route": "reject", "violations": violations,
                "reason": "unapproved vendor"}
    if vendor in policy.get("watchlist_vendors", []):
        violations.append(("R8", f"vendor {vendor} is on the watchlist - "
                                  "requires manual review"))
    if terms > policy["max_payment_terms_days"]:
        violations.append(("R5", f"payment terms Net {terms} exceed Net "
                                  f"{policy['max_payment_terms_days']}"))
    if amount > policy["requires_security_review_over"] and not request.get(
            "security_review_on_file"):
        violations.append(("R6", "no security review on file for spend over "
                                  f"${policy['requires_security_review_over']:,}"))
    if fields.get("invoice_amount") is not None and fields["invoice_amount"] != amount:
        violations.append(("R7", f"invoice ${fields['invoice_amount']:,.2f} "
                                  f"does not match contract ${amount:,.2f}"))
    if request.get("duplicate_invoice"):
        violations.append(("R9", "invoice number already submitted"))
    if fields.get("currency") and fields["currency"] != policy.get("currency", "USD"):
        violations.append(("R10", f"currency {fields['currency']} does not "
                                   f"match policy currency "
                                   f"{policy.get('currency', 'USD')}"))
    if fields.get("contract_expired"):
        violations.append(("R11", "contract has expired"))
    approved = request.get("approved_amount")
    if approved is not None and amount > approved:
        violations.append(("R12", f"requested ${amount:,.2f} exceeds "
                                   f"pre-approved ${approved:,.2f}"))
    if violations:
        return {"route": "escalate", "violations": violations,
                "reason": "; ".join(v[1] for v in violations)}
    if amount <= policy["auto_approve_limit"]:
        return {"route": "approve", "violations": [],
                "reason": f"${amount:,.2f} within auto-approve limit"}
    return {"route": "escalate", "violations": [],
            "reason": f"${amount:,.2f} needs manager/finance approval"}
