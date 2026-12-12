from __future__ import annotations

from decimal import Decimal

from wirepack.sieve import filter_where, group_summary, project_fields, top_k


def test_filter_where_and_operators() -> None:
    rows = [
        {"id": "1", "status": "OPEN", "amt": Decimal("100.00"), "note": "urgent"},
        {"id": "2", "status": "CLOSED", "amt": Decimal("50.00"), "note": "normal"},
        {"id": "3", "status": "OPEN", "amt": Decimal("250.50"), "note": "urgent vip"},
    ]
    filtered = filter_where(
        rows,
        where={"status": "OPEN", "amt": ("gte", Decimal("150")), "note": ("contains", "vip")},
    )
    assert [r["id"] for r in filtered] == ["3"]


def test_top_k_and_group_summary_decimal() -> None:
    rows = [
        {"region": "US", "amt": "10.50"},
        {"region": "US", "amt": "20.25"},
        {"region": "EU", "amt": "5.00"},
    ]
    top = top_k(rows, 2, key=lambda r: Decimal(r["amt"]), reverse=True)
    assert [r["amt"] for r in top] == ["20.25", "10.50"]

    summary = group_summary(
        rows,
        group_by="region",
        aggregations={"total": ("sum", "amt"), "max_amt": ("max", "amt"), "n": ("count", "amt")},
    )
    by_region = {s["region"]: s for s in summary}
    assert by_region["US"]["total"] == Decimal("30.75")
    assert by_region["US"]["max_amt"] == Decimal("20.25")
    assert by_region["US"]["_count"] == 2
    assert by_region["EU"]["total"] == Decimal("5.00")


def test_project_fields() -> None:
    rows = [{"a": 1, "b": 2, "c": 3}, {"a": 4, "b": 5}]
    projected = project_fields(rows, ["a", "c"], keep_missing=False)
    assert projected == [{"a": 1, "c": 3}, {"a": 4}]
    projected_keep = project_fields(rows, ["a", "c"], keep_missing=True)
    assert projected_keep == [{"a": 1, "c": 3}, {"a": 4, "c": None}]
