from __future__ import annotations

import json
from pathlib import Path

import wirepack

FIXTURES = Path(__file__).parent / "fixtures"


def test_version_and_fixtures_present() -> None:
    assert isinstance(wirepack.__version__, str)
    expected = [
        "odata_v2_sales_order.json",
        "odata_v4_cap_service.json",
        "rest_hateoas_orders.json",
        "adversarial_strings.json",
        "sample_csn.json",
    ]
    for filename in expected:
        path = FIXTURES / filename
        assert path.exists(), f"Missing fixture {filename}"
        json.loads(path.read_text(encoding="utf-8"))


def test_budget_exceeded_error_fields() -> None:
    err = wirepack.BudgetExceededError("max_tokens", 1000, 1250)
    assert err.limit_name == "max_tokens"
    assert err.limit == 1000
    assert err.observed == 1250


def test_default_tokenizer_estimated() -> None:
    tok = wirepack.DefaultCharTokenizer()
    assert "estimated" in tok.name
    assert tok.count_tokens("") == 0
    assert tok.count_tokens("abcd") == 1
    assert tok.count_tokens("abcde") == 2
