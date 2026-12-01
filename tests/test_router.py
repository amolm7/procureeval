import unittest

from procureeval.data import load_policy, load_requests
from procureeval.extractor import extract
from procureeval.router import route


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy()
        self.requests = {r["id"]: r for r in load_requests()}

    def test_blocked_vendor_rejected(self):
        req = self.requests["REQ-004"]
        decision = route(extract(req)["fields"], req, self.policy)
        self.assertEqual(decision["route"], "reject")

    def test_small_approved_request_auto_approves(self):
        req = self.requests["REQ-001"]
        decision = route(extract(req)["fields"], req, self.policy)
        self.assertEqual(decision["route"], "approve")

    def test_long_payment_terms_flagged(self):
        req = self.requests["REQ-005"]
        decision = route(extract(req)["fields"], req, self.policy)
        self.assertEqual(decision["route"], "escalate")
        self.assertTrue(any(v[0] == "R5" for v in decision["violations"]))

    def test_invoice_contract_mismatch_flagged(self):
        req = self.requests["REQ-006"]
        decision = route(extract(req)["fields"], req, self.policy)
        self.assertTrue(any(v[0] == "R7" for v in decision["violations"]))


class TestExtractor(unittest.TestCase):
    def test_extracts_amount_terms_vendor(self):
        req = {r["id"]: r for r in load_requests()}["REQ-001"]
        fields = extract(req)["fields"]
        self.assertEqual(fields["vendor"], "Acme Cloud")
        self.assertEqual(fields["amount"], 4200.0)
        self.assertEqual(fields["payment_terms_days"], 30)


if __name__ == "__main__":
    unittest.main()
