"""Suite 4: Offline 60-pair counterfactual pivotal-split benchmark & Wilson CI audit."""

from __future__ import annotations

import math

from wirepack.bench import run_pivotal_proof_benchmark
from wirepack.decision import ShadowAuditTracker


def test_pivotal_60_pairs_counterfactual_recall_and_cost_cut() -> None:
    """Verify A2 negative control fails while A3/A4/A5 achieve 100% target recall & >60% cut."""
    results = run_pivotal_proof_benchmark()
    by_arm = {r.arm: r for r in results}

    # 1. Negative control A2 (Blind Focus) MUST fail the planted pivotal splits
    assert by_arm["A2_Blind_Focus"].pivotal_recall_pct < 20.0

    # 2. A3 (L0 Full), A4 (L1 on scalar/interaction/aggregate), and A5 (L1 + 1-Round @probe)
    assert by_arm["A3_L0_Compact_Full"].pivotal_recall_pct == 100.0
    assert by_arm["A4_L1_Vault_1Call"].non_heavy_recall_pct == 100.0
    assert by_arm["A5_L1_Probe_Lazy"].pivotal_recall_pct == 100.0

    # 3. Zero numeric/ID fidelity violations on A3/A4/A5
    assert by_arm["A3_L0_Compact_Full"].fidelity_violations == 0
    assert by_arm["A4_L1_Vault_1Call"].fidelity_violations == 0
    assert by_arm["A5_L1_Probe_Lazy"].fidelity_violations == 0

    # 4. Blended cost checks (A3 <= A1, and A4/A5 > 60% cut vs A0 Raw + Prose)
    assert (
        by_arm["A3_L0_Compact_Full"].blended_cost_units
        <= by_arm["A1_Raw_Decision"].blended_cost_units
    )
    assert by_arm["A4_L1_Vault_1Call"].cost_cut_vs_a0_pct > 60.0
    assert by_arm["A5_L1_Probe_Lazy"].cost_cut_vs_a0_pct > 60.0


def test_pivotal_distractor_injection_zero_decision_flips() -> None:
    """Injecting +10, +30, and +100 irrelevant distractor fields causes 0 decision flips."""
    baseline = {r.arm: r for r in run_pivotal_proof_benchmark(extra_distractors=0)}
    for n_dist in (10, 30, 100):
        disturbed = {r.arm: r for r in run_pivotal_proof_benchmark(extra_distractors=n_dist)}
        assert disturbed["A3_L0_Compact_Full"].pivotal_recall_pct == 100.0
        exp_non_heavy = baseline["A4_L1_Vault_1Call"].non_heavy_recall_pct
        assert disturbed["A4_L1_Vault_1Call"].non_heavy_recall_pct == exp_non_heavy
        assert disturbed["A5_L1_Probe_Lazy"].pivotal_recall_pct == 100.0


def test_shadow_audit_tracker_wilson_95_ci() -> None:
    """Verify exact Wilson score 95% confidence interval math and alert threshold."""
    tracker = ShadowAuditTracker()
    for _ in range(100):
        tracker.record("APPROVE", "APPROVE")
    assert tracker.total == 100
    assert tracker.disagreements == 0
    assert tracker.rate == 0.0

    lo, hi = tracker.wilson_ci(z=1.96)
    assert lo == 0.0
    # Wilson upper bound for 0/100 at z=1.96 is z^2 / (n + z^2) ~= 0.03699 (3.7%)
    expected_hi = (1.96 * 1.96) / (100.0 + 1.96 * 1.96)
    assert math.isclose(hi, expected_hi, rel_tol=1e-6)
    assert 0.035 < hi < 0.04
    assert tracker.exceeds_threshold(threshold=0.02) is True
    assert tracker.exceeds_threshold(threshold=0.05) is False

    # Partial disagreements case
    t2 = ShadowAuditTracker()
    for i in range(50):
        t2.record("APPROVE", "ESCALATE" if i < 5 else "APPROVE")
    lo2, hi2 = t2.wilson_ci()
    assert 0.04 < lo2 < 0.10 < hi2 < 0.22
