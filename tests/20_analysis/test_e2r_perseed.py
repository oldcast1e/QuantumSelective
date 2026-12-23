# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_e2r_perseed.py (S1, plan v08 section 3.1).

G1 gain definition on hand-made cases (empty candidate set, uncertified ladder, no certified fixed policy,
   M equal to the ladder shots, strict domination bookkeeping).
G2 the per-seed pipeline reproduces `cc_a2_real_task_gain.analyze_seed` exactly on a synthetic dump, and
   the second variant reuses the cached calibration decisions.
M1 mixture share within 4 standard errors, exact stream consumption of `E2.mix`, replay does not advance
   the generator.
R1 relabel variant: stream definition, determinism, split separation, empirical error rate of the redrawn
   labels within 4 standard errors of the expected error of the transformed probabilities.
A1 aggregation: mean, SD, t interval, median, positive count (g = 0 is not positive), sign test,
   bootstrap reproducibility.
A2 old-aggregate definition and its comparison with a stored `cc_e2_heterogeneity` file.
D1 driver: refuses to overwrite, refuses non-default configuration without --out, small end-to-end run.
Synthetic data only; everything is written under pytest's tmp_path, never under the real results/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom, t as student_t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_e2_heterogeneity as E2          # noqa: E402
import cc_e2r_perseed as S                # noqa: E402


def _fx(spec):
    """{M: cov or None} -> fixed-record dict; None means the policy is not certified."""
    return {M: ({"certified": False} if c is None else {"certified": True, "test_cov": c}) for M, c in spec.items()}


def _lad(cov=None, shots=None):
    return {"certified": False} if cov is None else {"certified": True, "test_cov": cov, "test_shots": shots}


# ---- G1: gain definition ------------------------------------------------------------------------
def test_gain_best_fixed_within_ladder_budget():
    g, nondom, dom = S.gain_from_records(_fx({64: 0.50, 128: 0.55, 256: 0.70, 512: None}), _lad(0.60, 150.0))
    assert g == pytest.approx(0.60 - 0.55)               # M = 256 is above the ladder budget, ignored
    assert nondom is True and dom == []


def test_gain_budget_equal_to_ladder_shots_is_included():
    g, _, _ = S.gain_from_records(_fx({64: 0.40, 128: 0.58, 256: 0.90}), _lad(0.60, 128.0))
    assert g == pytest.approx(0.60 - 0.58)


def test_gain_uncertified_fixed_policy_is_ignored():
    g, _, _ = S.gain_from_records(_fx({64: 0.50, 128: None, 256: None}), _lad(0.60, 300.0))
    assert g == pytest.approx(0.10)


def test_gain_empty_candidate_set_subtracts_zero():
    # every certified fixed policy is more expensive than the ladder
    g, nondom, dom = S.gain_from_records(_fx({256: 0.70, 512: 0.75}), _lad(0.60, 100.0))
    assert g == pytest.approx(0.60)
    assert nondom is True and dom == []
    # no certified fixed policy at all
    g2, nondom2, _ = S.gain_from_records(_fx({64: None, 128: None}), _lad(0.55, 200.0))
    assert g2 == pytest.approx(0.55) and nondom2 is True


def test_gain_uncertified_ladder_is_minus_best_certified_fixed():
    g, nondom, dom = S.gain_from_records(_fx({64: 0.50, 128: 0.55, 1024: 0.80, 256: None}), _lad())
    assert g == pytest.approx(-0.80)                    # any M, not only the cheap ones
    assert nondom is None and dom == []


def test_gain_uncertified_ladder_and_no_fixed_is_exactly_zero():
    g, nondom, dom = S.gain_from_records(_fx({64: None, 128: None, 256: None}), _lad())
    assert g == 0.0 and math.copysign(1.0, g) == 1.0     # +0.0, not -0.0
    assert not (g > 0)
    assert nondom is None and dom == []


def test_gain_strict_domination_bookkeeping():
    # ladder (0.80, 300 shots) strictly dominates M512 and M1024; M256 is cheaper so it is not dominated
    g, nondom, dom = S.gain_from_records(_fx({256: 0.60, 512: 0.70, 1024: 0.80}), _lad(0.80, 300.0))
    assert dom == [512, 1024]
    assert nondom is True
    assert g == pytest.approx(0.80 - 0.60)               # M256 <= 300 is the only candidate
    # a fixed policy with higher coverage and fewer shots dominates the ladder
    g2, nondom2, dom2 = S.gain_from_records(_fx({128: 0.90}), _lad(0.80, 300.0))
    assert nondom2 is False and dom2 == []
    assert g2 == pytest.approx(-0.10)


def test_gain_positive_g_implies_nondominated_when_ladder_certified():
    rng = np.random.default_rng(0)
    for _ in range(200):
        fixed = _fx({M: (None if rng.random() < 0.2 else float(rng.random())) for M in E2.FIXED_MS})
        lad = _lad(float(rng.random()), float(rng.choice([64.0, 150.0, 300.0, 700.0, 1024.0])))
        g, nondom, _ = S.gain_from_records(fixed, lad)
        if g > 0:
            assert nondom is True                        # matches the plan v03 4.2 remark


# ---- helpers for synthetic dumps ----------------------------------------------------------------
def _toy_arrays(seed, n_dev=300, n_cal=600, n_test=600):
    r = np.random.default_rng(10_000 + seed)

    def split(n):
        z = r.normal(size=n) * 2.0
        p1 = 1.0 / (1.0 + np.exp(-z))
        p = np.stack([1.0 - p1, p1], axis=1)
        y = (r.random(n) < p1).astype(np.int8)
        return p, y

    (pd_, yd), (pc, yc), (pt, yt) = split(n_dev), split(n_cal), split(n_test)
    return {"p_exact_dev": pd_, "y_dev": yd, "p_exact_cal": pc, "y_cal": yc,
            "p_exact_test": pt, "y_test": yt, "seed": np.array(seed)}


def _write_toy(dir_, tag, seeds, **kw):
    dir_.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        np.savez(dir_ / f"cc_{tag}_seed{s}.npz", **_toy_arrays(s, **kw))


# ---- G2: equivalence with the A2 per-seed analysis ----------------------------------------------
def test_pipeline_matches_a2_analyze_seed_and_reuses_decisions():
    import cc_a2_real_task_gain as A2
    d = _toy_arrays(3)
    yd, yc, yt = (d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int))
    alpha = 0.8 * float((d["p_exact_dev"].argmax(1) != yd).mean())
    sim = S.SeedSim(3, d["p_exact_cal"], d["p_exact_test"])
    mine = sim.run(yc, yt, alpha)
    ref = A2.analyze_seed(d)
    assert mine["alpha"] == ref["alpha"]
    assert mine["g"] == ref["g"]
    assert mine["ladder"] == ref["ladder"]
    assert mine["fixed"] == ref["fixed"]
    assert mine["ladder_nondominated"] == ref["ladder_nondominated"]
    assert mine["fixed_Ms_strictly_dominated_by_ladder"] == ref["fixed_Ms_strictly_dominated_by_ladder"]
    assert mine["ladder"]["certified"] and any(v["certified"] for v in mine["fixed"].values())  # non-trivial
    # a second run with other labels must not recompute any calibration decision
    calls_before = {k: m.calls for k, m in sim.decide.items()}
    assert all(c == len(E2.LAMBDA_GRID) * len(E2.DSHOT_GRID) for c in calls_before.values())
    other = sim.run(1 - yc, yt, alpha)
    assert {k: m.calls for k, m in sim.decide.items()} == calls_before
    assert other["g"] != mine["g"] or other["ladder"] != mine["ladder"]


# ---- M1: mixture share --------------------------------------------------------------------------
def _beta_p(n, seed=0):
    r = np.random.default_rng(seed)
    p1 = r.beta(0.7, 0.7, size=n)
    return np.stack([1 - p1, p1], axis=1)


@pytest.mark.parametrize("h", [0.0, 0.15, 0.5, 0.7, 1.0])
def test_mixture_share_within_four_standard_errors(h):
    zs = []
    for seed in range(20):
        rng = np.random.default_rng(S.MIX_STREAM + seed)
        out, hard = S.mix_checked(_beta_p(2000, seed), h, rng, 0.3, 2.5)
        c = S.share_check(hard, h)
        zs.append(abs(c["z"]))
        assert out.shape == (2000, 2) and np.allclose(out.sum(1), 1.0)
    assert max(zs) <= S.Z_LIMIT
    if h in (0.0, 1.0):
        assert max(zs) == 0.0                              # degenerate: exactly 0 or all hard


def test_mixture_rows_follow_the_mask_and_stream_order_matches_e2():
    p = [_beta_p(500, 1), _beta_p(700, 2), _beta_p(900, 3)]
    r1, r2 = np.random.default_rng(S.MIX_STREAM + 5), np.random.default_rng(S.MIX_STREAM + 5)
    mine = [S.mix_checked(x, 0.7, r1, 0.3, 2.5) for x in p]
    ref = [E2.mix(x, 0.7, r2, 0.3, 2.5) for x in p]          # E2's own calls, dev -> cal -> test order
    for (out, hard), want, x in zip(mine, ref, p):
        assert np.array_equal(out, want)
        assert np.array_equal(out[hard], E2.temper(x[hard], 2.5))
        assert np.array_equal(out[~hard], E2.temper(x[~hard], 0.3))
    assert r1.bit_generator.state == r2.bit_generator.state    # identical stream consumption


def test_hard_mask_replay_does_not_advance_the_generator():
    rng = np.random.default_rng(7)
    state = rng.bit_generator.state
    m1 = S.hard_mask_replay(rng, 100, 0.4)
    assert rng.bit_generator.state == state
    assert np.array_equal(m1, np.random.default_rng(7).random(100) < 0.4)


# ---- R1: relabel variant ------------------------------------------------------------------------
def test_relabel_stream_definition_and_split_separation():
    p = E2.mix(_beta_p(1000, 4), 0.5, np.random.default_rng(1), 0.3, 2.5)
    y0, y1, y2 = (S.redraw_labels(p, 11, k) for k in (0, 1, 2))
    manual = (np.random.default_rng([52000 + 11, 1]).random(1000) < p[:, 1]).astype(int)
    assert np.array_equal(y1, manual)
    assert np.array_equal(y0, S.redraw_labels(p, 11, 0))      # deterministic
    assert not np.array_equal(y0, y1) and not np.array_equal(y1, y2)
    assert not np.array_equal(S.redraw_labels(p, 11, 1), S.redraw_labels(p, 12, 1))
    assert set(np.unique(y0)) <= {0, 1}


@pytest.mark.parametrize("h", [0.0, 0.5, 1.0])
def test_relabel_error_rate_matches_expected_error_of_transformed_probabilities(h):
    n = 400_000
    p = E2.mix(_beta_p(n, 9), h, np.random.default_rng(3), 0.3, 2.5)
    y = S.redraw_labels(p, 0, 2)
    c = S.label_check(p, y)
    expected = float((1.0 - p.max(1)).mean())                 # error of argmax under y ~ Bernoulli(p1)
    assert c["exp_err"] == pytest.approx(expected, abs=1e-12)
    assert abs(c["emp_err"] - expected) <= S.Z_LIMIT * c["se"]
    assert abs(c["z"]) <= S.Z_LIMIT
    assert c["se"] > 0


def test_label_check_detects_a_wrong_error_rate():
    p = E2.mix(_beta_p(100_000, 2), 0.5, np.random.default_rng(3), 0.3, 2.5)
    y_bad = (p.argmax(1) == 0).astype(int)                    # every label contradicts the prediction
    assert abs(S.label_check(p, y_bad)["z"]) > S.Z_LIMIT


# ---- A1: aggregation ----------------------------------------------------------------------------
def test_aggregate_matches_hand_computation():
    g = np.array([0.10] * 8 + [0.05] * 3 + [0.0] * 3 + [-0.20] * 6)    # 11 positive, 3 zeros, 6 negative
    a = S.aggregate(g)
    n = 20
    assert a["n_seeds"] == n
    assert a["mean_g"] == pytest.approx(g.sum() / n)
    assert a["sd_g_ddof1"] == pytest.approx(g.std(ddof=1))
    half = student_t.ppf(0.975, 19) * g.std(ddof=1) / math.sqrt(n)
    assert a["ci95_t"] == [pytest.approx(g.mean() - half), pytest.approx(g.mean() + half)]
    assert a["median_g"] == pytest.approx(np.median(g)) == pytest.approx(0.05)
    assert a["n_g_positive"] == 11                              # g = 0 is not positive
    assert a["sign_test_p_one_sided"] == pytest.approx(binom.sf(10, 20, 0.5))
    assert a["ci95_t_excludes_0"] == bool(g.mean() - half > 0 or g.mean() + half < 0)
    assert a["t_stat"] == pytest.approx(g.mean() / (g.std(ddof=1) / math.sqrt(n)))


def test_aggregate_zero_positive_and_constant_inputs():
    a = S.aggregate(np.full(20, -0.125))                       # dyadic value: the SD is exactly 0
    assert a["n_g_positive"] == 0 and a["sign_test_p_one_sided"] == 1.0
    assert a["sd_g_ddof1"] == 0.0 and a["t_stat"] is None
    assert a["ci95_t"] == [pytest.approx(-0.125), pytest.approx(-0.125)]
    assert a["ci95_boot_pct"] == [pytest.approx(-0.125), pytest.approx(-0.125)]
    z = S.aggregate(np.zeros(20))
    assert z["n_g_positive"] == 0 and z["median_g"] == 0.0 and z["sign_test_p_one_sided"] == 1.0


def test_aggregate_bootstrap_is_reproducible_and_uses_the_fixed_stream():
    g = np.random.default_rng(5).normal(0.03, 0.1, size=20)
    a, b = S.aggregate(g), S.aggregate(g)
    assert a["ci95_boot_pct"] == b["ci95_boot_pct"]
    idx = np.random.default_rng(53000).integers(0, 20, size=(10_000, 20))
    lo, hi = np.percentile(g[idx].mean(axis=1), [2.5, 97.5])
    assert a["ci95_boot_pct"] == [pytest.approx(lo), pytest.approx(hi)]
    assert a["n_boot"] == 10_000 and a["boot_seed"] == 53_000
    assert a["ci95_boot_pct"][0] <= g.mean() <= a["ci95_boot_pct"][1]


def test_sign_test_threshold_values():
    # plan v03: 15 of 20 positive gives p = 0.0207 (one-sided)
    g = np.array([0.1] * 15 + [-0.1] * 5)
    assert S.aggregate(g)["sign_test_p_one_sided"] == pytest.approx(0.0207, abs=5e-5)


# ---- A2: old aggregate definition ---------------------------------------------------------------
def _row(seed, fixed, lad):
    g, nondom, dom = S.gain_from_records(fixed, lad)
    return {"seed": seed, "alpha": 0.1, "fixed": {str(M): v for M, v in fixed.items()}, "ladder": lad,
            "g": g, "ladder_nondominated": nondom, "fixed_Ms_strictly_dominated_by_ladder": dom}


def _rows3():
    full = {M: None for M in E2.FIXED_MS}
    r0 = _row(0, _fx({**full, 64: 0.40, 128: 0.50, 256: 0.60}), _lad(0.55, 150.0))
    r1 = _row(1, _fx({**full, 64: 0.20}), _lad())                              # ladder not certified
    r2 = _row(2, _fx({**full, 64: 0.30, 512: 0.80}), _lad(0.70, 300.0))
    return [r0, r1, r2]


def test_old_aggregate_means_over_certified_seeds_and_gain():
    o = S.old_aggregate(_rows3(), [0.1, 0.2, 0.3])
    assert o["fixed"]["M64"]["cov"] == pytest.approx((0.40 + 0.20 + 0.30) / 3)
    assert o["fixed"]["M128"]["cov"] == pytest.approx(0.50) and o["fixed"]["M128"]["n_certified"] == 1
    assert o["fixed"]["M1024"]["cov"] is None
    assert o["ladder"]["cov"] == pytest.approx((0.55 + 0.70) / 2)
    assert o["ladder"]["shots"] == pytest.approx((150 + 300) / 2)
    assert o["seeds_evaluated"] == 2 and o["mean_margin"] == pytest.approx(0.2)
    # budget 225: candidates M64 (0.30) and M128 (0.50); M256 mean 0.60 is above the budget
    assert o["old_gain_best_fixed_cov"] == pytest.approx(0.50)
    assert o["old_gain_abs"] == pytest.approx(0.625 - 0.50)
    assert o["old_gain_rel"] == pytest.approx((0.625 - 0.50) / 0.50)
    # seed 0: ladder (0.55, 150) vs fixed (0.40, 64), (0.50, 128), (0.60, 256) -> not dominated; seed 2 too
    assert o["ladder_nondominated_seeds"] == 2


def test_old_aggregate_ladder_never_certified():
    full = {M: None for M in E2.FIXED_MS}
    rows = [_row(0, _fx({**full, 64: 0.3}), _lad()), _row(1, _fx({**full, 64: 0.4}), _lad())]
    o = S.old_aggregate(rows, [0.1, 0.1])
    assert o["ladder"]["cov"] is None and o["seeds_evaluated"] == 0
    assert o["old_gain_abs"] is None


def test_verify_old_aggregate_pass_and_detects_differences():
    cell = {"old_aggregate": S.old_aggregate(_rows3(), [0.1, 0.2, 0.3])}
    per_h = {"0.7": cell}
    old = {"by_h": {"0.7": {
        "mean_margin": cell["old_aggregate"]["mean_margin"],
        "fixed": {f"M{M}": {"cov": (float("nan") if cell["old_aggregate"]["fixed"][f"M{M}"]["cov"] is None
                                    else cell["old_aggregate"]["fixed"][f"M{M}"]["cov"]), "shots": float(M)}
                  for M in E2.FIXED_MS},
        "ladder": {"cov": cell["old_aggregate"]["ladder"]["cov"], "shots": cell["old_aggregate"]["ladder"]["shots"]},
        "ladder_nondominated_seeds": cell["old_aggregate"]["ladder_nondominated_seeds"],
        "seeds_evaluated": cell["old_aggregate"]["seeds_evaluated"]}}}
    v = S.verify_old_aggregate(per_h, old)
    assert v["pass"] and v["max_abs_diff"] == 0.0 and v["counts_equal"]
    bad = json.loads(json.dumps(old))
    bad["by_h"]["0.7"]["fixed"]["M64"]["cov"] += 1e-6
    assert not S.verify_old_aggregate(per_h, bad)["pass"]
    bad2 = json.loads(json.dumps(old))
    bad2["by_h"]["0.7"]["seeds_evaluated"] += 1
    v2 = S.verify_old_aggregate(per_h, bad2)
    assert not v2["pass"] and not v2["counts_equal"]
    bad3 = {"by_h": {**old["by_h"], "0.5": old["by_h"]["0.7"]}}                 # h missing in new output
    assert not S.verify_old_aggregate(per_h, bad3)["pass"]


def test_verify_checks_flags_values_beyond_four_se():
    ok = S.verify_checks([{"z": 1.0}, {"z": -3.9}], [{"z": 0.2}])
    assert ok["mixture_share"]["pass"] and ok["relabel_error_rate"]["pass"]
    bad = S.verify_checks([{"z": 4.5}], [{"z": -4.1}])
    assert not bad["mixture_share"]["pass"] and bad["mixture_share"]["n_beyond_4se"] == 1
    assert not bad["relabel_error_rate"]["pass"]


# ---- D1: driver ---------------------------------------------------------------------------------
def test_main_refuses_to_overwrite_existing_output(tmp_path):
    out = tmp_path / "x.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        S.main(["--tag", "toy", "--out", str(out), "--instances-dir", str(tmp_path)])
    assert "refusing to overwrite" in str(e.value)
    assert out.read_text(encoding="utf-8") == "{}"


def test_main_requires_out_for_non_default_configuration(tmp_path):
    with pytest.raises(SystemExit) as e:
        S.main(["--tag", "toy", "--h", "0.7"])
    assert "requires --out" in str(e.value)
    with pytest.raises(SystemExit):
        S.main(["--tag", "toy", "--max-seeds", "3"])


def test_main_refuses_checkpoint_dir_inside_results(tmp_path):
    _write_toy(tmp_path / "inst", "toy", [0, 1])
    with pytest.raises(SystemExit) as e:
        S.main(["--tag", "toy", "--h", "0.0", "--max-seeds", "2", "--out", str(tmp_path / "o.json"),
                "--instances-dir", str(tmp_path / "inst"), "--ckpt-dir", str(S.RESULTS / "ckpt_should_not_exist")])
    assert "results" in str(e.value)
    assert not (S.RESULTS / "ckpt_should_not_exist").exists()


def test_main_end_to_end_on_synthetic_dumps(tmp_path):
    inst, out, ck = tmp_path / "inst", tmp_path / "o.json", tmp_path / "ck"
    _write_toy(inst, "toy", [0, 1, 2])
    args = ["--tag", "toy", "--h", "0.0", "0.7", "--max-seeds", "2", "--out", str(out),
            "--instances-dir", str(inst), "--ckpt-dir", str(ck)]
    S.main(args)
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["config"]["variants"] == ["orig", "relabel"] and res["config"]["n_seeds"] == 2
    assert res["config"]["seeds"] == [0, 1]
    for v in ("orig", "relabel"):
        assert set(res["per_h"][v]) == {"0.0", "0.7"}
        for hk, cell in res["per_h"][v].items():
            rows = res["per_seed"][v][hk]
            assert len(rows) == 2 and cell["n_seeds"] == 2
            assert cell["mean_g"] == pytest.approx(np.mean([r["g"] for r in rows]))
            assert cell["n_g_positive"] == sum(r["g"] > 0 for r in rows)
            assert set(cell) >= {"ci95_t", "median_g", "ci95_boot_pct", "sign_test_p_one_sided", "old_aggregate"}
    assert res["verification"]["mixture_share"]["pass"] and res["verification"]["relabel_error_rate"]["pass"]
    assert "review_values_orig" not in res["verification"]            # non-default configuration
    assert len(res["mixture_checks"]) == 2 * 2 * 3 and len(res["label_checks"]) == 2 * 2 * 3
    assert not (S.RESULTS / out.name).exists()
    # rerunning the same command refuses (output exists); a different out resumes from the checkpoints
    with pytest.raises(SystemExit):
        S.main(args)
    out2 = tmp_path / "o2.json"
    S.main(args[:args.index("--out")] + ["--out", str(out2)] + args[args.index("--out") + 2:])
    res2 = json.loads(out2.read_text(encoding="utf-8"))
    assert res2["per_h"] == res["per_h"] and res2["per_seed"] == res["per_seed"]


def test_main_orig_only_variant_runs_and_has_no_relabel_output(tmp_path):
    inst, out = tmp_path / "inst", tmp_path / "o.json"
    _write_toy(inst, "toy", [0, 1])
    S.main(["--tag", "toy", "--variant", "orig", "--h", "0.7", "--max-seeds", "2", "--out", str(out),
            "--instances-dir", str(inst)])
    res = json.loads(out.read_text(encoding="utf-8"))
    assert list(res["per_h"]) == ["orig"] and res["label_checks"] == []
