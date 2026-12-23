"""Offline regressions for the S41 pre-submission analysis."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "20_analysis"))

import cc_e1_joint_grid as E1
import cc_s41_qpu as S41


def test_fixed_64_uses_the_first_bits_and_matches_the_main_paper():
    rng = np.random.default_rng(164)
    records = (rng.random((60, 256)) < np.linspace(0, 1, 60)[:, None]).astype(np.uint8)
    actual = S41.policy_decisions(records, (64,), 0.2, 0.05)
    expected = E1.fixed_decide(records[:, :64].sum(1), 64, 0.2, 0.05)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_array_equal(actual[2], np.full(60, 64))


def test_five_stage_ladder_matches_the_main_paper_for_all_three_arrays():
    rng = np.random.default_rng(165)
    records = (rng.random((80, 1024)) < np.linspace(0, 1, 80)[:, None]).astype(np.uint8)
    stages = (64, 128, 256, 512, 1024)
    trajectory = [records[:, :m].sum(1) for m in stages]
    expected = E1.ladder_decide(trajectory, 0.3, 0.05)
    for actual, reference in zip(S41.policy_decisions(records, stages, 0.3, 0.05), expected):
        np.testing.assert_array_equal(actual, reference)


def test_gate_uses_canonical_splits_and_plan_tie_break():
    labels = np.arange(3000) % 2
    noisy = labels.astype(float)
    noisy[:50] = 1 - noisy[:50]
    result = S41.simulate_gate(noisy, labels, labels, 0.1)
    assert result["passed"]
    primary = result["analyses"]["D0"]["primary"]
    assert primary["alpha"] == 0.8 * 0.1
    assert primary["level"] == 0.1 / 36
    chosen = primary["by_budget"]["256"]
    assert (chosen["policy"], chosen["dshot"], chosen["threshold"]) == ("M64", 0.01, 0.6)
    assert (chosen["test_accepted"], chosen["test_errors"]) == (1000, 0)
    assert result["analyses"]["D1"]["n_cal"] == 1500
    assert result["analyses"]["D2"]["n_cal"] == 390


def test_gate_reports_undefined_primary_and_absent_signal():
    labels = np.arange(3000) % 2
    result = S41.simulate_gate(labels, labels, labels, 0.1)
    assert not result["passed"]
    assert result["analyses"]["D0"]["primary"] is None
    assert result["analyses"]["D0"]["auxiliary"] is not None
    no_signal = S41.simulate_gate(np.ones(3000), labels, labels, 0.1)
    assert not no_signal["passed"]
    assert no_signal["analyses"] == {}


D2_ORDER = 500 + np.random.default_rng([41, 1]).permutation(1500)


def test_reduced_analysis_uses_included_counts_and_the_first_390_present_d2_inputs():
    labels = np.arange(3000) % 2
    ids = np.random.default_rng([41, 0]).permutation(3000)[:2000]
    records = np.broadcast_to(labels[ids, None], (2000, 256)).copy()
    records[ids < 50] = 1 - records[ids < 50]
    result = S41.analyze_records(records, labels, 0.1, input_ids=ids)
    assert result["analyses"]["D0"]["n_dev"] == int((ids < 500).sum())
    assert result["analyses"]["D0"]["n_test"] == int((ids >= 2000).sum())
    assert result["analyses"]["D2"]["n_cal"] == 390
    present = [int(i) for i in D2_ORDER if i in set(ids.tolist())]
    assert S41.d2_inputs(ids).tolist() == present[:390]


def test_d2_rule_is_unchanged_for_six_jobs():
    """J = 6: the first 390 of default_rng([41, 1]).permutation (the definition before the reduced-run rule)."""
    assert S41.d2_inputs(np.arange(3000)).tolist() == D2_ORDER[:390].tolist()
    assert S41.d2_inputs(np.random.default_rng(5).permutation(3000)).tolist() == D2_ORDER[:390].tolist()


def test_d2_is_skipped_below_390_calibration_inputs():
    keep_cal = D2_ORDER[100:489]                                        # 389 calibration inputs
    ids = np.concatenate([np.arange(500), keep_cal, np.arange(2000, 3000)])
    assert S41.d2_inputs(ids) is None
    assert S41.d2_inputs(np.concatenate([ids, D2_ORDER[:1]])).tolist() == \
        [int(D2_ORDER[0])] + [int(i) for i in D2_ORDER[100:489]]
    labels = np.arange(3000) % 2
    records = np.broadcast_to(labels[ids, None], (len(ids), 256)).copy()
    records[ids < 40] = 1 - records[ids < 40]
    result = S41.analyze_records(records, labels, 0.1, input_ids=ids)
    d2 = result["analyses"]["D2"]
    assert d2["skipped"] and d2["n_cal_available"] == 389 and "D0" in result["analyses"]


def test_section4_synthetic_records_reproduce_the_stored_fixed_64_decisions(monkeypatch):
    """Plan section 4: records made from known p (the A1 calibration counts of sb_ts seed 0, default_rng(1000)
    binomial(64, p_1)) give the stored main analysis's fixed-64 decisions. A1 tests every chain from lambda = 0.60
    down at delta/18; with development records that accept everything the S41 start is 0.60 as well, and the S41
    fixed-64 family (3 chains at delta/9) has the A1 level when delta is set to 0.05."""
    root = Path(__file__).resolve().parents[2]
    dump, stored = root / "results" / "instances" / "cc_sb_ts_seed0.npz", root / "results" / "cc_a1_fixed_sequence_sb_ts.json"
    if not dump.exists() or not stored.exists():
        pytest.skip("main dump or stored A1 result not present")
    row = next(r for r in json.loads(stored.read_text(encoding="utf-8"))["per_seed"] if r["seed"] == 0)
    primary = row["procedures"]["primary"]
    with np.load(dump) as d:
        p_cal, y_cal = np.asarray(d["p_exact_cal"]), np.asarray(d["y_cal"]).astype(int)
        alpha = 0.8 * float(np.mean(np.asarray(d["p_exact_dev"]).argmax(1) != np.asarray(d["y_dev"])))
    assert alpha == row["alpha"]
    k = E1.fixed_sim(p_cal, 64, np.random.default_rng(1000)).astype(int)
    records = np.zeros((3000, 256), dtype=np.int64)
    records[:500] = 1
    records[500:2000] = np.arange(256)[None, :] < k[:, None]
    labels = np.ones(3000, dtype=int)
    labels[500:2000] = y_cal
    ids = np.arange(3000)
    monkeypatch.setattr(S41, "DELTA_FWER", 0.05)
    out = S41._certify(records, labels, ids < 500, (ids >= 500) & (ids < 2000), ids >= 2000, S41.POLICIES[:1], alpha)
    assert out["level"] == pytest.approx(primary["level"], rel=1e-12)
    grid_desc = sorted(S41.LAMBDA_GRID.tolist(), reverse=True)
    got = set()
    for chain in out["chains"]:
        assert chain["start"]["threshold"] == grid_desc[0]
        n = chain["n_certified"]
        assert n == primary["chain_prefix_len"][f"M64|dshot={chain['dshot']}"]
        got |= {(round(t, 4), chain["dshot"]) for t in grid_desc[:n]}
    want = {(round(c[1], 4), c[2]) for c in primary["certified_configs"] if c[0] == "M64"}
    assert got == want and len(want) == 18 + 15 + 14


def test_gate_cli_records_both_source_hashes(tmp_path):
    labels = np.arange(3000) % 2
    p1 = labels.astype(float)
    p1[:50] = 1 - p1[:50]
    probs = np.column_stack((1 - p1, p1))
    payload = {"seed": 0, "weights": np.zeros((3, 8, 3)), "scales": np.ones((3, 8))}
    for split, start, stop in (("dev", 0, 500), ("cal", 500, 2000), ("test", 2000, 3000)):
        payload[f"y_{split}"] = labels[start:stop]
        payload[f"p_exact_{split}"] = probs[start:stop]
    ref, sim = (tmp_path / name for name in ("cc_sb_ts_seed0.npz", "cc_sb_ts_dn1_s41_seed0.npz"))
    np.savez(ref, **payload)
    np.savez(sim, **payload)
    out = tmp_path / "gate.json"
    assert S41.main(["--reference", str(ref), "--simulation", str(sim), "--out", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["passed"] and sorted(result["inputs_sha256"]) == sorted((ref.name, sim.name))
