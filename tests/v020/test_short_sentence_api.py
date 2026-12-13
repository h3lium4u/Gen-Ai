"""Adversarial test suite for short-sentence responses, tiny payloads, and negative ROI edges."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import pytest

import wirepack
from wirepack.codec.input import serialize_json, shape_input
from wirepack.codec.output import build_key_map, rehydrate_detailed
from wirepack.decision import (
    DecisionSpec,
    NumRange,
    build_decision_instruction,
    parse_decision,
)
from wirepack.types import DefaultCharTokenizer, RehydrationError
from wirepack.vault import DisclosurePolicy

# ---------------------------------------------------------------------------
# Section A: Tiny Payload & Short-Sentence Input Overhead Guard
# ---------------------------------------------------------------------------


def test_a1_tiny_edit_breakeven_guard_skips_keymap_and_table_bloat() -> None:
    """Tiny 3-field edit and 2-row list trip break-even guards cleanly (zero net bloat)."""
    tiny = {
        "id": "00045",
        "status": "PENDING",
        "note": "Customer asked for express shipping.",
    }
    km_full = build_key_map(tiny, mode="full")
    km_delta = build_key_map(tiny, mode="delta")
    assert km_full.skipped_by_breakeven is True and km_full.legend == ""
    assert km_delta.skipped_by_breakeven is True and km_delta.legend == ""

    sh_full = shape_input(tiny, output_mode="full")
    sh_delta = shape_input(tiny, output_mode="delta")
    sh_read = shape_input(tiny, output_mode="read")
    assert sh_full.legend == "" and sh_full.shape == "compact_json"
    assert sh_delta.legend == "" and sh_delta.shape == "compact_json"
    assert sh_read.legend == "" and sh_read.key_map == {}

    # Even on 25-field wide dicts, output_mode="read" & default tiny 4-field omit KEYMAP:
    four_f = {
        "order_id": "00045",
        "status": "PENDING",
        "amount": "12.50",
        "note": "Customer asked for express shipping.",
    }
    assert build_key_map(four_f, mode="full").skipped_by_breakeven is True
    med_25 = {**{f"field_{i:02d}": f"value_{i:02d}" for i in range(21)}, **four_f}
    assert build_key_map(med_25, mode="read").skipped_by_breakeven is True
    sh_med_read = shape_input(med_25, output_mode="read")
    assert sh_med_read.legend == "" and sh_med_read.key_map == {}

    # Tiny 2-row narrow list: below min_table_rows=3 AND @table hint > savings -> stays compact_json
    tiny_rows = [
        {"id": "00045", "st": "OK"},
        {"id": "00046", "st": "NO"},
    ]
    sh_rows = shape_input(tiny_rows)
    assert sh_rows.shape == "compact_json"
    assert sh_rows.format_hint is None


def test_a2_tiny_vs_medium_vs_large_lens_crossover_and_negative_roi_manifest() -> None:
    """Measure exact crossover & expose negative ROI on tiny L1 payloads with >32-char strings."""
    tok = DefaultCharTokenizer()
    spec = DecisionSpec(
        actions=("APPROVE", "REJECT"),
        reasons={"R": "Decision {action}."},
    )

    # 1. Tiny 4-field record carrying a 38-char 1-sentence note (> 32-char scalar_inline cap)
    tiny_4 = {
        "id": "00045",
        "status": "PENDING",
        "amount": "12.50",
        "note": "Customer asked for express shipping.",  # 38 chars -> 10 est tok > 8
    }
    raw_tiny_prompt = f"Decide APPROVE/REJECT in one short sentence.\n{serialize_json(tiny_4)}"
    raw_tiny_tok = tok.count_tokens(raw_tiny_prompt)

    with wirepack.Run(session_id="tiny-l1") as run:
        v_l0 = run.expose(tiny_4, tier="L0")
        v_l1 = run.expose(tiny_4, intent="decide", risk="medium")
        # Fix 1: Per-field + whole-manifest rollback keeps short note inline & omits @vault!
        assert "note" not in v_l1.parked_paths
        assert v_l1.manifest_text == ""
        assert "Customer asked for express shipping." in v_l1.inline_text
        p_l1 = run.build_decision_prompt(
            v_l1, spec, static_blocks=["Rule."], user_message="Decide."
        )
        p_l0 = run.build_decision_prompt(
            v_l0, spec, static_blocks=["Rule."], user_message="Decide."
        )
        assert v_l0.manifest_text == ""
        assert "@probe" not in p_l0.static_prefix
        assert tok.count_tokens(p_l1.dynamic_suffix) <= raw_tiny_tok

    # 2. Large 50-field + 40 history rows: Wirepack L1 cuts total prompt tokens uncached (~37%+)
    # and dynamic tokens by >50% (even bigger savings when static prefix hits prompt cache)
    large_50: dict[str, Any] = {f"attr_{i:02d}": f"v{i}" for i in range(47)}
    large_50.update(
        {
            "order_id": "00045",
            "amount": "500.50",
            "returns": [{"seq": f"{i:03d}", "amount": "15.00"} for i in range(40)],
            "has_more": False,
        }
    )
    raw_large_tok = tok.count_tokens(
        f"Decide APPROVE/REJECT in one short sentence.\n{serialize_json(large_50)}"
    )
    with wirepack.Run(session_id="large-l1") as run_lg:
        v_lg = run_lg.expose(large_50, intent="decide", risk="medium")
        p_lg = run_lg.build_decision_prompt(
            v_lg, spec, static_blocks=["Rule."], user_message="Decide."
        )
        l1_large_dyn = tok.count_tokens(p_lg.dynamic_suffix)
        l1_large_tok = tok.count_tokens(p_lg.static_prefix + "\n" + p_lg.dynamic_suffix)
        assert l1_large_tok < raw_large_tok * 0.70
        assert l1_large_dyn < raw_large_tok * 0.50


# ---------------------------------------------------------------------------
# Section B: Terse / 1-Sentence Output Modes
# ---------------------------------------------------------------------------


def test_b1_one_sentence_deterministic_template_under_50pct_output_tokens() -> None:
    """@decision + deterministic 1-sentence template beats raw prose tokens with 0 drift."""
    tok = DefaultCharTokenizer()
    payload = {
        "order_id": "00045",
        "amount": "12500.50",
        "returns": [{"id": f"R{i}", "amt": "10.00"} for i in range(9)],
        "has_more": False,
    }
    spec = DecisionSpec(
        actions=("APPROVE", "REJECT"),
        reasons={
            "HIGH_RETURNS": (
                "Refund for order {order_id} ({amount}) rejected due to {returns.count} "
                "returns in 30 days."
            )
        },
        required_evidence=("order_id", "returns.count"),
    )
    with wirepack.Run(session_id="b1-tmpl") as run:
        view = run.expose(payload, intent="decide", risk="medium")
        ev_o = view.evidence_by_path["order_id"].id
        ev_c = view.evidence_by_path["returns.count"].id
        compact_out = f"@decision\naction=REJECT\nr=HIGH_RETURNS\nev={ev_o},{ev_c}"
        dec = run.parse_decision(compact_out, view, spec, strict=True)

    assert dec.status == "READY"
    assert (
        dec.text == "Refund for order 00045 (12500.50) rejected due to 9 returns in 30 days."
    )
    raw_1sentence_prose = (
        "After checking account records, the refund for order 00045 totaling 12500.50 "
        "is rejected due to 9 historical returns recorded within the recent 30 day window."
    )
    assert tok.count_tokens(compact_out) < 0.5 * tok.count_tokens(raw_1sentence_prose)


def test_b2_capped_free_text_escape_allow_other_chars() -> None:
    """allow_other_chars=90 permits 1 terse sentence and bounds/rejects 3-sentence bloat."""
    payload = {"order_id": "00045", "status": "OPEN"}
    spec = DecisionSpec(actions=("ESCALATE",), allow_other_chars=90)

    with wirepack.Run(session_id="b2-other") as run:
        view = run.expose(payload)
        short_65 = "Customer reported damaged packaging and requested manual inspection."
        assert len(short_65) <= 90
        r_ok = run.parse_decision(
            f"@decision\naction=ESCALATE\nother={short_65}\nev=E1",
            view,
            spec,
            strict=True,
        )
        assert r_ok.other == short_65

        chatty_280 = (
            "Sentence one explains the background in full detail for the customer support agent. "
            "Sentence two summarizes three prior tickets that are mostly unrelated to this claim. "
            "Sentence three repeats the same recommendation once again for thoroughness in prose."
        )
        assert len(chatty_280) >= 240
        r_trunc = run.parse_decision(
            f"@decision\naction=ESCALATE\nother={chatty_280}\nev=E1",
            view,
            spec,
            strict=False,
        )
        assert len(r_trunc.other) == 90
        assert "truncated_other" in r_trunc.notes

        with pytest.raises(RehydrationError):
            run.parse_decision(
                f"@decision\naction=ESCALATE\nother={chatty_280}\nev=E1",
                view,
                spec,
                strict=True,
            )


def test_b3_chain_of_draft_vs_none_stays_in_static_cached_prefix() -> None:
    """reasoning='draft' stays inside frozen static_prefix without lowering max_tokens."""
    payload = {"order_id": "00045", "amount": "50.00"}
    spec_none = DecisionSpec(actions=("APPROVE", "DENY"), reasoning="none")
    spec_draft = DecisionSpec(actions=("APPROVE", "DENY"), reasoning="draft")

    assert "@probe" in build_decision_instruction(spec_none)
    draft_instr = build_decision_instruction(spec_draft)
    assert "Chain-of-Draft" in draft_instr

    with wirepack.Run(session_id="b3-draft") as run:
        v1 = run.expose(payload)
        v2 = run.expose({"order_id": "00099", "amount": "80.00"})
        p1 = run.build_decision_prompt(v1, spec_draft, static_blocks=["Sys v1."], user_message="Go")
        p2 = run.build_decision_prompt(v2, spec_draft, static_blocks=["Sys v1."], user_message="Go")
        assert "Chain-of-Draft" in p1.static_prefix
        assert p1.prefix_hash == p2.prefix_hash


def test_b4_lazy_one_sentence_prose_shares_exact_prefix_hash() -> None:
    """build_explanation_prompt shares byte-identical prefix_hash with initial decision prompt."""
    payload = {"order_id": "00045", "amount": "500.50"}
    spec = DecisionSpec(
        actions=("APPROVE", "DENY"),
        reasons={"LOW_RISK": "Order {order_id} ({amount}) approved."},
    )
    with wirepack.Run(session_id="b4-lazy") as run:
        view = run.expose(payload)
        p_dec = run.build_decision_prompt(
            view, spec, static_blocks=["System rules v1."], policy_text="Static policy."
        )
        dec = run.parse_decision("@decision\naction=APPROVE\nr=LOW_RISK\nev=E1", view, spec)
        p_exp = run.build_explanation_prompt(
            view,
            dec,
            static_blocks=["System rules v1."],
            spec=spec,
            policy_text="Static policy.",
            user_message="Reply in one short sentence.",
        )
        assert p_dec.prefix_hash == p_exp.prefix_hash


# ---------------------------------------------------------------------------
# Section C: Hostile & Edge-Case Short-Sentence LLM Outputs
# ---------------------------------------------------------------------------


def test_c_hostile_and_terse_llm_outputs() -> None:
    """Plain English, terse JSON prose, stripped zeros/cents, BOM, trailing comma, scalars."""
    payload = {"order_id": "00045", "amount": "500.50", "status": "PENDING"}
    spec = DecisionSpec(
        actions=("APPROVE", "DENY"),
        numbers={"approved_amt": NumRange(0, 10_000, scale=2)},
        reasons={"OK": "Approved {order_id} for {amount}"},
    )
    view = wirepack.plan_exposure(payload)

    # 1. Plain 1-sentence English reply (no JSON/tags) -> fail-open ABSTAIN vs RehydrationError
    with wirepack.Run() as run:
        plain = "Approve the refund for order 00045."
        d_plain = run.parse_decision(plain, view, spec, strict=False)
        assert d_plain.status == "ABSTAIN" and d_plain.fallback_used is True
        assert run.report().fallback_count == 1
        with pytest.raises(RehydrationError):
            run.parse_decision(plain, view, spec, strict=True)

    # 2. 1-sentence prose wrapping tiny JSON + BOM + trailing comma + hallucinated E99
    terse_json = '\ufeffApproved: {"action": "APPROVE", "ev": ["E1", "E99"],}'
    d_open = parse_decision(terse_json, view, spec, strict=False)
    assert d_open.action == "APPROVE"
    assert d_open.evidence_verified is False
    assert d_open.dropped_evidence_refs == ("E99",)
    with pytest.raises(RehydrationError):
        parse_decision(terse_json, view, spec, strict=True)

    # 3. Stripped leading zeros (45) and dropped decimal cents (500.5)
    # In edit/rehydrate mode, FieldContract restores exact "00045" and "500.50"
    shaped = shape_input([payload])
    rehyd = rehydrate_detailed(
        '[{"order_id": 45, "amount": 500.5, "status": "APPROVED"}]',
        shaped,
        strict=True,
    )
    assert rehyd.value[0]["order_id"] == "00045"
    assert rehyd.value[0]["amount"] == "500.50"

    # In DecisionSpec, scale=2 quantizes numeric slot 500.5 -> Decimal("500.50"),
    # and template pulls exact untouched "00045" & "500.50" from scrubbed_payload
    d_num = parse_decision(
        '{"action": "APPROVE", "reasons": ["OK"], "approved_amt": 500.5, "ev": ["E1"]}',
        view,
        spec,
        strict=True,
    )
    assert d_num.numbers["approved_amt"] == Decimal("500.50")
    assert d_num.text == "Approved 00045 for 500.50"

    # 4. Empty string, single word "OK", bare JSON scalar '"Approved"'
    for bad in ("", "OK", '"Approved"'):
        d_bad = parse_decision(bad, view, spec, strict=False)
        assert d_bad.status == "ABSTAIN" and d_bad.fallback_used is True
        with pytest.raises(RehydrationError):
            parse_decision(bad, view, spec, strict=True)


# ---------------------------------------------------------------------------
# Section D: Different API Topologies Using Short Sentences
# ---------------------------------------------------------------------------


def test_d_four_short_sentence_api_topologies() -> None:
    """Chatbot quick-reply, UI recommendation banner, REST/GraphQL errors, 5-call warm cache."""
    tok = DefaultCharTokenizer()

    # 1. Chatbot / Support Quick-Reply API (small 5-field ticket -> flag honest raw comparison)
    ticket_5 = {
        "ticket_id": "T-100",
        "channel": "chat",
        "priority": "normal",
        "language": "en",
        "subject": "User asking where their invoice PDF link went.",
    }
    spec_chat = DecisionSpec(actions=("SEND_LINK", "ESCALATE"))
    with wirepack.Run() as r_chat:
        v_chat = r_chat.expose(ticket_5, intent="decide", risk="medium")
        p_chat = r_chat.build_decision_prompt(v_chat, spec_chat, static_blocks=["Support bot."])
        raw_tok = tok.count_tokens(json.dumps(ticket_5))
        wire_tok = tok.count_tokens(p_chat.static_prefix + p_chat.dynamic_suffix)
        assert wire_tok > raw_tok  # Honestly documents uncached small-ticket overhead

    # 2. UI Recommendation Banner API (50-field order + 60 history rows -> 1-sentence banner wins)
    banner_order: dict[str, Any] = {f"f_{i:02d}": f"v{i}" for i in range(47)}
    banner_order.update(
        {
            "order_id": "00088",
            "tier": "VIP",
            "returns": [{"id": f"R{i}", "amount": "10.00"} for i in range(60)],
            "has_more": False,
        }
    )
    spec_banner = DecisionSpec(
        actions=("SHOW_VIP_PERK", "NO_BANNER"),
        reasons={"VIP": "Offer {tier} free express upgrade on order {order_id}."},
    )
    with wirepack.Run() as r_ban:
        v_ban = r_ban.expose(banner_order, intent="decide", risk="medium")
        p_ban = r_ban.build_decision_prompt(v_ban, spec_banner, static_blocks=["Banner engine."])
        dec_ban = r_ban.parse_decision(
            "@decision\naction=SHOW_VIP_PERK\nr=VIP\nev=E1", v_ban, spec_banner
        )
        assert dec_ban.text == "Offer VIP free express upgrade on order 00088."
        assert (
            tok.count_tokens(p_ban.dynamic_suffix)
            < tok.count_tokens(json.dumps(banner_order)) * 0.4
        )

    # 3. REST / GraphQL Status Check API -> non-empty errors/RETURN stay visible
    gql_err = {
        "data": {"order": {"id": "001", "long_blob": "Z" * 200}},
        "errors": [{"message": "Inventory service degraded"}],
    }
    odata_err = {
        "d": {
            "OrderID": "001",
            "Description": "Long filler " * 20,
            "RETURN": [{"TYPE": "E", "MESSAGE": "Credit blocked"}],
        }
    }
    v_gql = wirepack.plan_exposure(
        gql_err, tier="L2", focus_fields=["errors"], policy=DisclosurePolicy()
    )
    v_od = wirepack.plan_exposure(odata_err, tier="L2", focus_fields=["OrderID"])
    assert "Inventory service degraded" in v_gql.inline_text
    assert "Credit blocked" in v_od.inline_text

    # 4. Multi-Turn Warm-Cache Session (5 sequential calls -> byte-identical prefix_hash)
    spec_seq = DecisionSpec(
        actions=("ALLOW", "BLOCK"),
        reasons={"RES": "Ticket {ticket_id} set to {action}."},
    )
    hashes: list[str] = []
    with wirepack.Run(session_id="warm-5") as r_warm:
        for i in range(5):
            vi = r_warm.expose({"ticket_id": f"T-{i:03d}", "priority": "low"})
            pi = r_warm.build_decision_prompt(
                vi, spec_seq, static_blocks=["Rules v1."], user_message=f"Call {i}"
            )
            hashes.append(pi.prefix_hash)
            ri = r_warm.parse_decision("@decision\naction=ALLOW\nr=RES\nev=E1", vi, spec_seq)
            assert ri.text == f"Ticket T-{i:03d} set to ALLOW."
    assert len(set(hashes)) == 1


def test_e_v021_rollback_security_conditional_probe_and_unique_seq_counts() -> None:
    """Verify L1 prefix stability, security on rollback, L0/0-round probe omit, and seq counts."""
    spec = DecisionSpec(actions=("ALLOW", "BLOCK"), reasons={"R": "Res {action}."})
    spec_no_probe = DecisionSpec(actions=("ALLOW", "BLOCK"), max_probe_rounds=0)

    # 1. Denied secrets NEVER un-park during whole-manifest rollback!
    sec_payload = {
        "order_id": "001",
        "Customer": {"SSN": "999-00-1234"},
        "short_longish": "B" * 80,  # parked alone -> rollback checks deny_paths!
    }
    pol = DisclosurePolicy(deny_paths=("Customer.SSN",))
    v_sec = wirepack.plan_exposure(sec_payload, intent="decide", risk="medium", policy=pol)
    assert "999-00-1234" not in v_sec.inline_text
    assert "Customer.SSN" in v_sec.ledger.denied
    assert v_sec.manifest_text == ""  # short_longish rolled back safely without leaking SSN

    # 2. L0 & max_probe_rounds=0 omit @probe boilerplate, while mixed L1 calls keep identical hash!
    with wirepack.Run() as run:
        v_l0 = run.expose({"order_id": "001", "note": "Z" * 200}, tier="L0")
        v_l1_inline = run.expose(
            {"order_id": "001", "note": "short"}, intent="decide", risk="medium"
        )
        v_l1_parked = run.expose(
            {"order_id": "002", "note": "Z" * 200}, intent="decide", risk="medium"
        )
        p_l0 = run.build_decision_prompt(v_l0, spec, static_blocks=["Sys."])
        p_no_probe = run.build_decision_prompt(v_l1_parked, spec_no_probe, static_blocks=["Sys."])
        p_l1_a = run.build_decision_prompt(v_l1_inline, spec, static_blocks=["Sys."])
        p_l1_b = run.build_decision_prompt(v_l1_parked, spec, static_blocks=["Sys."])

        assert "@probe" not in p_l0.static_prefix
        assert "@probe" not in p_no_probe.static_prefix
        assert "@probe" in p_l1_a.static_prefix
        assert p_l1_a.prefix_hash == p_l1_b.prefix_hash

    # 3. Derived facts skips all-unique seq columns, while emitting repeating categorical counts
    list_payload = {
        "order_id": "001",
        "returns": [
            {"seq": f"{i:03d}", "status": "RETURNED", "amt": "10.00"} for i in range(5)
        ],
        "has_more": False,
    }
    v_list = wirepack.plan_exposure(list_payload, intent="decide", risk="medium")
    assert "returns.seq: counts=" not in v_list.facts_text
    assert "returns.status: counts={RETURNED:5}" in v_list.facts_text

