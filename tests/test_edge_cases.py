"""Tests for the expanded dataset (REQ-013..REQ-030) and rules R8-R12."""
import unittest

from procureeval.data import load_policy, load_requests
from procureeval.evaluate import run_one
from procureeval.extractor import extract
from procureeval.router import route


class TestNewCases(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy()
        self.requests = {r["id"]: r for r in load_requests()}

    def _decision(self, req_id):
        req = self.requests[req_id]
        return route(extract(req)["fields"], req, self.policy)

    def test_watchlist_small_request_escalates(self):
        d = self._decision("REQ-027")
        self.assertEqual(d["route"], "escalate")
        self.assertTrue(any(v[0] == "R8" for v in d["violations"]))

    def test_watchlist_large_request_escalates(self):
        d = self._decision("REQ-028")
        self.assertEqual(d["route"], "escalate")
        self.assertTrue(any(v[0] == "R8" for v in d["violations"]))

    def test_duplicate_invoice_escalates(self):
        for req_id in ("REQ-023", "REQ-030"):
            d = self._decision(req_id)
            self.assertEqual(d["route"], "escalate", req_id)
            self.assertTrue(any(v[0] == "R9" for v in d["violations"]), req_id)

    def test_euro_invoice_escalates_on_currency(self):
        d = self._decision("REQ-024")
        self.assertEqual(d["route"], "escalate")
        self.assertTrue(any(v[0] == "R10" for v in d["violations"]))
        fields = extract(self.requests["REQ-024"])["fields"]
        self.assertEqual(fields["currency"], "EUR")
        self.assertEqual(fields["amount"], 3200.0)

    def test_expired_contract_escalates(self):
        d = self._decision("REQ-025")
        self.assertEqual(d["route"], "escalate")
        self.assertTrue(any(v[0] == "R11" for v in d["violations"]))

    def test_partial_approval_escalates(self):
        d = self._decision("REQ-026")
        self.assertEqual(d["route"], "escalate")
        self.assertTrue(any(v[0] == "R12" for v in d["violations"]))

    def test_vendor_only_in_prose_escalates(self):
        d = self._decision("REQ-018")
        self.assertEqual(d["route"], "escalate")

    def test_missing_payment_terms_still_approves(self):
        d = self._decision("REQ-016")
        self.assertEqual(d["route"], "approve")

    def test_typo_vendor_rejected_as_unapproved(self):
        d = self._decision("REQ-022")
        self.assertEqual(d["route"], "reject")


class TestMessyExtractor(unittest.TestCase):
    def setUp(self):
        self.requests = {r["id"]: r for r in load_requests()}

    def test_usd_prefix_amount(self):
        fields = extract(self.requests["REQ-019"])["fields"]
        self.assertEqual(fields["amount"], 12500.0)
        self.assertEqual(fields["currency"], "USD")

    def test_amount_without_cents(self):
        fields = extract(self.requests["REQ-020"])["fields"]
        self.assertEqual(fields["amount"], 9800.0)

    def test_prose_payment_terms(self):
        fields = extract(self.requests["REQ-017"])["fields"]
        self.assertEqual(fields["payment_terms_days"], 45)

    def test_contract_amount_beats_earlier_distractor(self):
        fields = extract(self.requests["REQ-013"])["fields"]
        self.assertEqual(fields["amount"], 14500.0)

    def test_oblique_expiry_language_is_a_known_miss(self):
        # REQ-029 ("the agreement lapsed") is the documented baseline
        # failure: the rule-based extractor only recognises "expired".
        req = self.requests["REQ-029"]
        result = run_one(req, load_policy())
        self.assertFalse(result["route_correct"])
        self.assertFalse(result["violation_caught"])


if __name__ == "__main__":
    unittest.main()
