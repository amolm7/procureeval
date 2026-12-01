"""Data loading: policy + synthetic purchase requests (ground truth included)."""
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_policy():
    return json.loads((DATA_DIR / "policy.json").read_text())


def load_requests():
    return json.loads((DATA_DIR / "requests.json").read_text())
