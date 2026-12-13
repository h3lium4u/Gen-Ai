"""Suite 2: End-to-end production flows across 5 topologies, 6 industries, APIs & providers."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

import wirepack
from wirepack.adapters.gemini import extract_usage as extract_gemini_usage
from wirepack.adapters.openai_compat import extract_usage as extract_openai_usage
from wirepack.adapters.sap_ai_core import extract_usage as extract_sap_usage
from wirepack.decision import DecisionSpec, NumRange
from wirepack.vault import DisclosurePolicy

# ---------------------------------------------------------------------------
# Topology Flow A..E across 6 Industry Domains
# ---------------------------------------------------------------------------


def test_flow_a_middleware_ecommerce_refund_l1_vault_and_deterministic_text() -> None:
    """Flow A (Middleware Decision): E-commerce refund with 60-row return history & L1 Vault."""
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    returns = [
        {
            "return_id": f"R{i:04d}",
            "amount": "25.00" if i < 59 else "950.00",
            "created_at": "2026-12-01T10:00:00Z" if i < 30 else "2026-08-01T10:00:00Z",
            "reason": "damaged" if i < 58 else "counterfeit_claim",
        }
        for i in range(60)
    ]
    payload = {
        "order_id": "0000012345",
        "currency": "USD",
        "order_amount": "120.50",
        "customer_tier": "GOLD",
        "returns": returns,
        "has_more": False,
        "warehouse_inspection": "Checked parcel seal and barcode weight; " * 6,
    }
    spec = DecisionSpec(
        actions=("APPROVE", "DENY", "ESCALATE"),
        numbers={"discount_pct": NumRange(0, 25, scale=2)},
        reasons={
            "VIP_PARTIAL": (
                "Order {order_id} approved at {discount_pct}% discount (USD {order_amount})"
            )
        },
        required_evidence=("order_id", "returns.amount.sum"),
    )

    with wirepack.Run(session_id="flow-a-ecom", max_tokens=20_000) as run:
        view = run.expose(payload, intent="decide", risk="medium", now=now)
        assert view.tier == "L1"
        # 60-row array is parked and summarized via exact Decimal sum
        assert "returns" in view.parked_paths
        assert view.evidence_by_path["returns.amount.sum"].value == Decimal("2425.00")
        assert view.evidence_by_path["returns.created_at.last_30d"].value == 30
        assert view.ledger.complete is True

        prompt = run.build_decision_prompt(
            view,
            spec,
            static_blocks=["System: E-commerce refund engine."],
            user_message="Decide refund discount.",
        )
        assert "@vault:" in prompt.dynamic_suffix
        assert "@facts:" in prompt.dynamic_suffix

        ev_id_order = view.evidence_by_path["order_id"].id
        ev_id_sum = view.evidence_by_path["returns.amount.sum"].id
        llm_resp = (
            f"@decision\naction=APPROVE\nreasons=VIP_PARTIAL\n"
            f"discount_pct=15\nev={ev_id_order},{ev_id_sum}"
        )
        res = run.parse_decision(llm_resp, view, spec, strict=True)
        assert res.status == "READY"
        assert res.action == "APPROVE"
        assert res.numbers["discount_pct"] == Decimal("15.00")
        assert res.text == "Order 0000012345 approved at 15.00% discount (USD 120.50)"
        assert res.evidence_verified is True

        rep = run.report()
        assert rep.estimated.input_tokens_saved > 0


def test_flow_b_high_risk_l0_erp_and_lazy_prose_prefix_stability() -> None:
    """Flow B (High-Risk L0 + Lazy Prose): 80-col SAP OData V2 with shared static prefix_hash."""
    erp_row = {f"ZZ_Field_{i:02d}": f"v{i}" for i in range(76)}
    erp_row.update(
        {
            "SalesOrder": "0000099881",
            "NetAmount": "12500.50",
            "CreditBlock": True,
            "CreatedOn": "/Date(1700000000000+0120)/",
        }
    )
    odata_payload = {
        "d": {
            "__metadata": {"type": "API_SALES_ORDER_SRV.A_SalesOrderType"},
            **erp_row,
            "RETURN": [{"TYPE": "W", "MESSAGE": "Credit exposure near limit"}],
        }
    }
    spec = DecisionSpec(
        actions=("RELEASE", "HOLD"),
        reasons={"CREDIT_HOLD": "Sales order {SalesOrder} held due to credit risk ({NetAmount})"},
    )
    sys_prompt = "ERP credit release policy v2."

    with wirepack.Run(session_id="flow-b-erp") as run:
        view = run.expose(odata_payload, intent="decide", risk="high")
        assert view.tier == "L0"
        assert view.parked_paths == {}

        p_dec = run.build_decision_prompt(
            view,
            spec,
            static_blocks=[sys_prompt],
            user_message="Evaluate credit block.",
        )
        ev_so = view.evidence_by_path["SalesOrder"].id
        dec = run.parse_decision(
            f'{{"action": "HOLD", "reasons": ["CREDIT_HOLD"], "ev": ["{ev_so}"]}}',
            view,
            spec,
            strict=True,
        )
        assert dec.status == "READY"
        assert dec.action == "HOLD"
        assert dec.text == "Sales order 0000099881 held due to credit risk (12500.50)"

        # Lazy prose prompt reuses exact static blocks & spec -> IDENTICAL prefix_hash!
        p_exp = run.build_explanation_prompt(
            view,
            dec,
            static_blocks=[sys_prompt],
            spec=spec,
        )
        assert p_dec.prefix_hash == p_exp.prefix_hash


@pytest.mark.asyncio
async def test_flow_c_probe_sync_and_async_cross_record_resolver_warm_cache() -> None:
    """Flow C (1-Round Closed-Loop Probe): RAM field + r: resolver + subtree with warm prefix."""
    claim_payload = {
        "claim_id": "CLM-0042",
        "risk_score": "0.82",
        "warehouse": {
            "inspection": "Package seal tampered at sorting hub B; photo attached.",
            "inspector_id": "INSP-9",
        },
        "carrier": {
            f"meta_{i:02d}": f"m_{i}" for i in range(12)
        },
    }
    claim_payload["carrier"]["restriction"] = "HAZMAT_PROHIBITED"

    spec = DecisionSpec(
        actions=("APPROVE", "DENY", "ESCALATE"),
        reasons={"CARRIER_FLAG": "Claim {claim_id} escalated: {carrier.restriction}"},
        max_probe_rounds=1,
    )

    def external_resolver(path: str) -> Any:
        if path == "customer.returns_30d":
            return {"count": 7, "chargeback_ratio": "0.45"}
        raise KeyError(path)

    seen_hashes: list[str] = []

    def sim_ollama_sync(prompt: wirepack.PromptResult) -> str:
        seen_hashes.append(prompt.prefix_hash)
        if len(seen_hashes) == 1:
            # Ollama-compatible zero-tool-API text @probe protocol!
            return "@probe\np1=warehouse.inspection\np2=carrier.*\np3=r:customer.returns_30d"
        return "@decision\naction=ESCALATE\nreasons=CARRIER_FLAG\nev=E1"

    with wirepack.Run(session_id="flow-c-sync") as run:
        view = run.expose(
            claim_payload,
            intent="decide",
            risk="medium",
            policy=DisclosurePolicy(max_probe_fields=20),
            resolver=external_resolver,
        )
        res = run.decide_loop(
            view,
            spec,
            sim_ollama_sync,
            static_blocks=["Claims adjudication policy."],
            user_message="Assess claim CLM-0042.",
            resolver=external_resolver,
        )
        assert res.status == "READY"
        assert res.action == "ESCALATE"
        assert "HAZMAT_PROHIBITED" in res.text
        assert len(seen_hashes) == 2
        assert seen_hashes[0] == seen_hashes[1]
        assert view.probe_rounds == 1
        assert "customer.returns_30d" in view.probed_paths
        assert "warehouse.inspection" in view.probed_paths

    # AsyncRun parity with identical behavior
    async_hashes: list[str] = []

    async def sim_ollama_async(prompt: wirepack.PromptResult) -> str:
        async_hashes.append(prompt.prefix_hash)
        if len(async_hashes) == 1:
            return "@probe\np1=warehouse.inspection\np2=r:customer.returns_30d"
        return "@decision\naction=ESCALATE\nreasons=CARRIER_FLAG\nev=E1"

    async with wirepack.AsyncRun(session_id="flow-c-async") as arun:
        aview = arun.expose(claim_payload, intent="decide", risk="medium")
        ares = await arun.decide_loop(
            aview,
            spec,
            sim_ollama_async,
            static_blocks=["Claims adjudication policy."],
            user_message="Assess claim CLM-0042.",
            resolver=external_resolver,
        )
        assert ares.status == "READY"
        assert ares.action == "ESCALATE"
        assert async_hashes[0] == async_hashes[1] == seen_hashes[0]


def test_flow_d_rule_gate_short_circuit_and_agentic_tool_invalidation() -> None:
    """Flow D (Rule Gate + Agentic Tool Loop): $0 trivial gate & mid-write cache invalidation."""
    spec = DecisionSpec(actions=("APPROVE", "ESCALATE"))

    # 1. Trivial Fintech payment auto-approved in Python for $0 tokens
    small_payment = {"account_id": "0000012345", "amount": "5.00", "kyc_verified": True}
    with wirepack.Run(session_id="flow-d-gate") as run_gate:
        v_gate = run_gate.expose(
            small_payment,
            gate=lambda d: "APPROVE" if Decimal(d["amount"]) <= Decimal("10") else None,
        )
        assert v_gate.gate_short_circuit is True
        calls = 0

        def _should_not_run(_p: wirepack.PromptResult) -> str:
            nonlocal calls
            calls += 1
            return "@decision\naction=ESCALATE"

        dec = run_gate.decide_loop(v_gate, spec, _should_not_run)
        assert calls == 0
        assert dec.status == "READY"
        assert dec.action == "APPROVE"

    # 2. Non-trivial SaaS escalation with agentic read/write invalidation on exception
    ref_calls = 0

    def fetch_policy_ref(tier: str) -> dict[str, Any]:
        nonlocal ref_calls
        ref_calls += 1
        return {"tier": tier, "sla_hours": 4}

    def update_ticket_fails() -> None:
        raise RuntimeError("Downstream BAPI timeout")

    with wirepack.Run(session_id="flow-d-tools") as run:
        r_ref = run.wrap_read(fetch_policy_ref, volatile=False)
        w_fail = run.wrap_write(update_ticket_fails)

        assert r_ref("ENTERPRISE")["sla_hours"] == 4
        assert r_ref("ENTERPRISE")["sla_hours"] == 4
        assert ref_calls == 1  # Dedup hit

        with pytest.raises(RuntimeError, match="BAPI timeout"):
            w_fail()

        # Cache MUST be invalidated even when write raised!
        assert r_ref("ENTERPRISE")["sla_hours"] == 4
        assert ref_calls == 2


def test_flow_e_mixed_edit_and_decision_and_shadow_parity() -> None:
    """Flow E (Mixed Edit + Decision + Shadow): Co-exists with v0.1.1 Delta Edit cleanly."""
    edit_payload = {"LogisticsID": "00099", "Carrier": "OLD_AIR", "Status": "B"}
    triage_payload = {"claim_id": "HC-771", "priority": "URGENT", "notes": "Routine admin review."}
    spec = DecisionSpec(actions=("ROUTE_A", "ROUTE_B"))

    with wirepack.Run(session_id="flow-e-mixed") as run:
        # Endpoint 1: v0.1.1 Delta Edit
        shaped = run.shape_input(edit_payload, id_field="LogisticsID", output_mode="delta")
        edited = run.rehydrate('{"Carrier": "SEA_FREIGHT"}', shaped, mode="delta")
        assert edited == {"LogisticsID": "00099", "Carrier": "SEA_FREIGHT", "Status": "B"}

        # Endpoint 2: v0.2.0 Decision Lens in same Run
        view = run.expose(triage_payload, intent="decide", risk="medium")
        dec = run.parse_decision("@decision\naction=ROUTE_A\nev=E1", view, spec)
        assert dec.status == "READY"

    with wirepack.Run(session_id="flow-e-shadow", shadow=True) as srun:
        sshaped = srun.shape_input(edit_payload)
        assert sshaped.payload is edit_payload
        assert sshaped.shape == "passthrough"
        sview = srun.expose(triage_payload)
        assert sview.inline_data == triage_payload
        assert srun.report().shadow is True


def test_multi_api_and_multi_provider_compatibility() -> None:
    """Verify OData V2/V4, GraphQL data+errors, REST multi-list, HTML/XML & all provider usages."""
    # 1. GraphQL 200 OK with BOTH data and errors preserves errors!
    gql = {
        "data": {"payment": {"id": "00010", "amount": "999.99"}},
        "errors": [{"message": "Rate limit warning on subsidiary account"}],
    }
    v_gql = wirepack.plan_exposure(gql, intent="decide", risk="medium")
    assert "errors" in v_gql.inline_data
    assert "Rate limit warning" in v_gql.inline_text

    # 2. OData V4 $expand + nextLink marks partial completeness cleanly
    od4 = {
        "@odata.context": "$metadata#Orders",
        "@odata.nextLink": "Orders?$skip=10",
        "value": [{"OrderID": "001", "Amount": "10.00"}],
    }
    v_od4 = wirepack.plan_exposure(od4, intent="decide", risk="medium")
    assert v_od4.pagination.truncated == "true"

    # 3. Non-JSON HTML 502 / XML passthrough
    v_html = wirepack.plan_exposure("<html><body>502 Bad Gateway</body></html>")
    assert v_html.shape == "passthrough"
    assert "502 Bad Gateway" in v_html.inline_text

    # 4. All provider usage formats inside Decision Run
    with wirepack.Run(session_id="providers") as run:
        # OpenAI dict with nested cached_tokens + reasoning_tokens (no double count)
        u1 = run.record_usage(
            {
                "prompt_tokens": 500,
                "completion_tokens": 40,
                "total_tokens": 540,
                "prompt_tokens_details": {"cached_tokens": 400},
                "completion_tokens_details": {"reasoning_tokens": 25},
            }
        )
        assert u1.completion_tokens == 40
        assert u1.cached_tokens == 400

        # Anthropic cache_read_input_tokens vs cache_creation_input_tokens
        u2 = run.record_usage(
            {
                "input_tokens": 300,
                "output_tokens": 20,
                "cache_read_input_tokens": 200,
                "cache_creation_input_tokens": 100,
            }
        )
        assert u2.cached_tokens == 200

        # Gemini REST camelCase & SDK snake_case object
        u3 = run.record_usage(
            {
                "usageMetadata": {
                    "promptTokenCount": 600,
                    "candidatesTokenCount": 15,
                    "thoughtsTokenCount": 35,
                    "totalTokenCount": 650,
                    "cachedContentTokenCount": 500,
                }
            }
        )
        assert u3.completion_tokens == 50 and u3.cached_tokens == 500

        sdk_gem = SimpleNamespace(
            usage_metadata=SimpleNamespace(
                prompt_token_count=200,
                candidates_token_count=10,
                thoughts_token_count=5,
                total_token_count=215,
                cached_content_token_count=128,
            )
        )
        assert extract_gemini_usage(sdk_gem).completion_tokens == 15
        assert extract_openai_usage(
            {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        ).total_tokens == 15
        # SAP AI Core omits cached_tokens -> honest None
        sap_u = extract_sap_usage(
            {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        )
        assert sap_u.cached_tokens is None


def test_scouts_custom_ratios_bm25_and_affinity_ema_roundtrip(tmp_path: Any) -> None:
    """Verify Minority/MAD/Null/BM25/Custom scouts + AffinityStore save/load EMA promotion."""
    from wirepack.scouts import (
        AffinityStore,
        CrossFieldRatioScout,
        SequenceScout,
        ThresholdScout,
        run_scouts,
        schema_fingerprint,
    )

    payload = {
        "order_amount": "100.00",
        "chargeback_amount": "45.00",
        "account_age_days": 2,
        "warranty_policy_notes": "Warranty dispute escalation when inspection fails.",
        "events": [
            {"id": "1", "amt": "10.00", "status": "FAIL", "flag": False, "owner": "A"},
            {"id": "2", "amt": "10.00", "status": "FAIL", "flag": False, "owner": "A"},
            {"id": "3", "amt": "10.00", "status": "FAIL", "flag": False, "owner": "A"},
            {"id": "4", "amt": "10.00", "status": "OK", "flag": False, "owner": "A"},
            {"id": "5", "amt": "10.00", "status": "OK", "flag": False, "owner": "A"},
            {"id": "6", "amt": "10.00", "status": "OK", "flag": False, "owner": "A"},
            {"id": "7", "amt": "5000.00", "status": "OK", "flag": True, "owner": None},
        ],
    }
    report = run_scouts(
        payload,
        parked_paths=["warranty_policy_notes", "chargeback_amount", "account_age_days", "events"],
        policy_text="Escalation rules for warranty dispute inspection",
        reveal_when={
            "chargeback_amount": CrossFieldRatioScout("chargeback_amount", "order_amount", "0.3"),
            "account_age_days": ThresholdScout("account_age_days", 7, op="lt"),
            "events": SequenceScout("events", "status", "FAIL", consecutive=3),
        },
        max_promoted_flags=8,
    )
    assert "chargeback_amount" in report.promoted_paths
    assert "account_age_days" in report.promoted_paths
    assert "events" in report.promoted_paths
    assert "events.flag" in report.promoted_paths
    assert "events.amt" in report.promoted_paths
    assert "events.owner" in report.promoted_paths
    assert "warranty_policy_notes" in report.promoted_paths

    # AffinityStore EMA update, save/load round-trip, and auto-promotion >= 0.35
    store_path = tmp_path / "affinity.json"
    store = AffinityStore()
    fp = schema_fingerprint(payload)
    for _ in range(10):
        store.record_outcome(fp, ["warranty_policy_notes"], all_paths=list(payload.keys()))
    store.save(store_path)

    loaded = AffinityStore.load(store_path)
    assert loaded.load_warnings == []
    assert "warranty_policy_notes" in loaded.get_promoted(fp, min_ema=0.35)

