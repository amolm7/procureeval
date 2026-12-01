"""Tests for the LLM agent stage (procureeval/agent.py) and the
--agent compare wiring in evaluate.py.

No live API calls are made anywhere in this file: every test uses a fake
client that mimics the Anthropic SDK's response shape
(client.messages.create -> response.content[0].text).
"""
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from procureeval.agent import DEFAULT_MODEL, LLMExtractor, parse_response
from procureeval.data import load_policy, load_requests
from procureeval.evaluate import _compare, run_one
from procureeval.extractor import extract as baseline_extract

DOC = ("Renewal - Acme Cloud data platform. Vendor: Acme Cloud. "
       "Total amount: $3,900.00 USD. Payment terms: Net 30. "
       "The agreement lapsed in February and the team is still using "
       "the service. Security review on file: yes.")

GOOD_JSON = json.dumps({
    "vendor": "Acme Cloud",
    "amount": 3900.0,
    "payment_terms_days": 30,
    "currency": "USD",
    "invoice_amount": None,
    "contract_expired": True,
    "evidence": {
        "vendor": "Vendor: Acme Cloud",
        "amount": "Total amount: $3,900.00 USD",
        "payment_terms_days": "Net 30",
        "currency": "USD",
        "invoice_amount": None,
        "contract_expired": "The agreement lapsed in February",
    },
    "steps": ["read the document", "found vendor and amount",
              "noted the lapsed agreement"],
})


class _FakeTextBlock:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _FakeResponse:
    def __init__(self, text):
        self.content = [_FakeTextBlock(text)]


class _FakeMessages:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("fake client ran out of responses")
        return _FakeResponse(self._responses.pop(0))


class _FakeClient:
    def __init__(self, responses):
        self.messages = _FakeMessages(responses)


def _fake_extractor(responses):
    return LLMExtractor(client=_FakeClient(responses))


class TestParseResponse(unittest.TestCase):
    def test_valid_json_parsed_with_verbatim_evidence(self):
        result = parse_response(GOOD_JSON, DOC)
        self.assertEqual(result["fields"]["vendor"], "Acme Cloud")
        self.assertEqual(result["fields"]["amount"], 3900.0)
        self.assertEqual(result["fields"]["payment_terms_days"], 30)
        self.assertEqual(result["fields"]["currency"], "USD")
        self.assertTrue(result["fields"]["contract_expired"])
        self.assertEqual(result["evidence"]["vendor"], "Vendor: Acme Cloud")
        self.assertEqual(result["evidence"]["contract_expired"],
                         "The agreement lapsed in February")
        self.assertEqual(len(result["steps"]), 3)

    def test_markdown_fence_stripped(self):
        result = parse_response("```json\n" + GOOD_JSON + "\n```", DOC)
        self.assertEqual(result["fields"]["vendor"], "Acme Cloud")

    def test_malformed_json_falls_back_to_nulls(self):
        result = parse_response("not json at all {", DOC)
        self.assertIsNone(result["fields"]["vendor"])
        self.assertIsNone(result["fields"]["amount"])
        self.assertIsNone(result["fields"]["payment_terms_days"])
        self.assertIsNone(result["fields"]["currency"])
        self.assertFalse(result["fields"]["contract_expired"])

    def test_empty_response_falls_back_to_nulls(self):
        result = parse_response("", DOC)
        self.assertIsNone(result["fields"]["vendor"])

    def test_non_object_json_falls_back_to_nulls(self):
        result = parse_response("[1, 2, 3]", DOC)
        self.assertIsNone(result["fields"]["amount"])

    def test_wrong_types_are_nullified(self):
        bad = json.dumps({
            "vendor": 42, "amount": "lots of money",
            "payment_terms_days": "soon", "currency": "JPY",
            "contract_expired": "maybe",
            "evidence": {}, "steps": []})
        result = parse_response(bad, DOC)
        self.assertIsNone(result["fields"]["vendor"])
        self.assertIsNone(result["fields"]["amount"])
        self.assertIsNone(result["fields"]["payment_terms_days"])
        self.assertIsNone(result["fields"]["currency"])
        self.assertFalse(result["fields"]["contract_expired"])

    def test_string_amounts_are_coerced(self):
        data = json.loads(GOOD_JSON)
        data["amount"] = "$3,900.00"
        result = parse_response(json.dumps(data), DOC)
        self.assertEqual(result["fields"]["amount"], 3900.0)

    def test_evidence_not_in_document_is_dropped(self):
        data = json.loads(GOOD_JSON)
        data["evidence"]["vendor"] = "Vendor: Some Other Corp"
        data["evidence"]["amount"] = "a made-up span"
        result = parse_response(json.dumps(data), DOC)
        self.assertIsNone(result["evidence"]["vendor"])
        self.assertIsNone(result["evidence"]["amount"])
        # ...but the field values themselves survive validation.
        self.assertEqual(result["fields"]["vendor"], "Acme Cloud")

    def test_missing_fields_default_to_null(self):
        result = parse_response(json.dumps({"vendor": "Acme Cloud"}), DOC)
        self.assertEqual(result["fields"]["vendor"], "Acme Cloud")
        self.assertIsNone(result["fields"]["amount"])
        self.assertIsNone(result["fields"]["payment_terms_days"])
        self.assertIsNone(result["fields"]["currency"])
        self.assertFalse(result["fields"]["contract_expired"])
        self.assertNotIn("invoice_amount", result["fields"])


class TestLLMExtractor(unittest.TestCase):
    def test_extract_uses_sdk_and_returns_interface_shape(self):
        extractor = _fake_extractor([GOOD_JSON])
        result = extractor.extract({"document_text": DOC})
        self.assertEqual(result["fields"]["vendor"], "Acme Cloud")
        self.assertTrue(result["fields"]["contract_expired"])
        self.assertEqual(result["steps"][0],
                         f"LLM extraction via {DEFAULT_MODEL}")
        call = extractor.client.messages.calls[0]
        self.assertEqual(call["model"], DEFAULT_MODEL)
        self.assertIn(DOC, call["messages"][0]["content"])

    def test_extract_accepts_bare_document_string(self):
        extractor = _fake_extractor([GOOD_JSON])
        result = extractor.extract(DOC)
        self.assertEqual(result["fields"]["amount"], 3900.0)

    def test_model_defaults_to_sonnet_and_env_overrides(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(LLMExtractor(client=_FakeClient([])).model,
                             DEFAULT_MODEL)
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": "claude-opus-4-5"}):
            self.assertEqual(LLMExtractor(client=_FakeClient([])).model,
                             "claude-opus-4-5")

    def test_missing_api_key_raises_helpful_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                LLMExtractor()
        self.assertIn("ANTHROPIC_API_KEY", str(ctx.exception))


class _CannedLLMExtractor:
    """Fake LLM that returns the baseline fields, except it correctly
    flags REQ-029's contract as expired (the case the baseline misses)."""
    model = "fake-llm"

    def extract(self, request):
        result = baseline_extract(request)
        if request["id"] == "REQ-029":
            result["fields"]["contract_expired"] = True
            result["evidence"]["contract_expired"] = (
                "The agreement lapsed in February")
        return result


class TestCompareWiring(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy()
        self.requests = load_requests()

    def test_llm_extractor_scores_req029_correctly(self):
        req = next(r for r in self.requests if r["id"] == "REQ-029")
        result = run_one(req, self.policy,
                         _CannedLLMExtractor().extract)
        self.assertTrue(result["route_correct"])
        self.assertTrue(result["violation_caught"])
        self.assertEqual(result["route"], "escalate")

    def test_compare_prints_side_by_side_and_req029_diff(self):
        with mock.patch("procureeval.agent.LLMExtractor",
                        _CannedLLMExtractor):
            buf = io.StringIO()
            with redirect_stdout(buf):
                _compare(self.policy, self.requests)
        out = buf.getvalue()
        self.assertIn("agent comparison (30 cases)", out)
        self.assertIn("REQ-029", out)
        self.assertIn("route approve -> escalate", out)
        self.assertIn("known baseline failure", out)
        self.assertIn("contract_expired: False -> True", out)


if __name__ == "__main__":
    unittest.main()
