# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s27_classwise_certificate.py (S27, plan v14c section 3).

Synthetic dumps and stored files only (no real result file is read):
  * the intersection-union p-value equals the maximum of the two class p-values (hand computation with scipy), the certified set
    equals an independent fixed-sequence loop, a configuration with no accepted input of a class is never certified (not even at
    level 1) and ends its chain, a zero target gives no certified configuration, one "class" reproduces A1's overall test
  * class targets from the dev split, class counts sum to the overall counts, the dev balanced accuracy criterion
  * the cell statistics against a hand example (undeployed seeds, classes without accepted inputs, exceeding targets) and the
    reading rule
  * end to end: the result equals an independent recomputation, a tampered stored S8 aborts without output, output once, refusal to
    overwrite, --checks-only and --criterion-only write nothing, a task below the criterion is refused, the worker pool equals
    inline, plan-hash refusal, a tag registered by a runner (third dataset), importing changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s14_classwise as S14  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s27_classwise_certificate as S27  # noqa: E402

SEEDS = [0, 1, 2]
N = (400, 1500, 800)                       # dev, cal, test sizes of the synthetic dumps


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _dump(path: Path, s: int):
    rng = np.random.default_rng(700 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        q = np.where(rng.random(m) < 0.5, rng.beta(0.12, 0.12, m), rng.uniform(0.2, 0.8, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _make_inputs(root: Path, tag: str, seeds, bacc=0.8):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    rows = []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            rows.append(S8.analyse_seed(d, procs=("fs_d54",)))
    (rd / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": rows}, default=float), encoding="utf-8")
    _criterion_file(rd, tag, seeds, bacc)
    return rd


def _criterion_file(rd: Path, tag: str, seeds, bacc):
    runs = [{"seed": s, "train_info": {"selected_dev_bacc": bacc + 0.001 * s}} for s in seeds]
    (rd / f"cc_{tag}.json").write_text(json.dumps({"runs": runs}), encoding="utf-8")


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s27"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S27.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setitem(S27.TAG_SEEDS, "q12_ts", SEEDS)


def _run(rd, od, *extra, tag="sb_ts", workers="1"):
    return S27.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra])


def _copy(src, tmp_path, name="res"):
    rd = tmp_path / name
    shutil.copytree(src, rd)
    return rd


# ----------------------------------------------------------------------------------- the definition
def _random_counts(rng, K=2, C=18, H=20):
    m = rng.integers(1, 700, size=(K, C, H))
    k = np.minimum(m, rng.integers(0, 40, size=(K, C, H)))
    return m, k


def test_intersection_union_pvalue_is_the_maximum_of_the_class_pvalues():
    rng = np.random.default_rng(1)
    m, k = _random_counts(rng)
    alphas = [0.07, 0.11]
    order = A1.primary_order(A1.LAMBDA_GRID)
    for level in (A1.DELTA_FWER / 54, 0.01, 0.2):
        cert, p = S27.class_certify(m, k, alphas, level, order)
        p0, p1 = binom.cdf(k[0], m[0], alphas[0]), binom.cdf(k[1], m[1], alphas[1])
        assert np.array_equal(p, np.maximum(p0, p1))
        hand = np.zeros(cert.shape, bool)
        for c in range(cert.shape[0]):
            for h in order[c]:
                if p[c, h] <= level:
                    hand[c, h] = True
                else:
                    break
        assert np.array_equal(cert, hand)
    # the configuration p-value is not the product, the minimum or a Bonferroni-multiplied value
    assert not np.array_equal(p, np.minimum(p0, p1)) and not np.array_equal(p, 2 * np.maximum(p0, p1))


def test_hand_example_one_class_dominates_the_other():
    m = np.array([[[300]], [[300]]])
    k = np.array([[[1]], [[25]]])                       # class 0: 1/300 errors, class 1: 25/300
    alphas = [0.05, 0.05]
    order = np.zeros((1, 1), dtype=np.int64)
    p0, p1 = binom.cdf(1, 300, 0.05), binom.cdf(25, 300, 0.05)
    assert p0 < 1e-3 < p1
    cert, p = S27.class_certify(m, k, alphas, 1e-3, order)
    assert p[0, 0] == pytest.approx(p1) and not cert[0, 0]                      # the larger p-value decides
    cert, p = S27.class_certify(m, k, alphas, 0.5, order)
    assert p[0, 0] == pytest.approx(p1) and cert[0, 0] == (p1 <= 0.5)


def test_configuration_with_no_accepted_input_of_a_class_is_not_certified():
    m = np.full((2, 1, 20), 200)
    k = np.zeros((2, 1, 20), dtype=int)
    order = A1.primary_order(A1.LAMBDA_GRID, n_chains=1)
    cert, p = S27.class_certify(m, k, [0.1, 0.1], 1e-3, order)
    assert cert.all()                                                          # all certified when both classes are present
    m2 = m.copy()
    m2[1, 0, 12] = 0                                                           # class 1 has no accepted input at hypothesis 12
    cert2, p2 = S27.class_certify(m2, k, [0.1, 0.1], 1e-3, order)
    assert np.isnan(p2[0, 12]) and not cert2[0, 12]
    pos = list(order[0]).index(12)
    assert cert2[0, order[0][:pos]].all() and not cert2[0, order[0][pos:]].any()    # the chain ends there
    cert3, _ = S27.class_certify(m2, k, [0.1, 0.1], 1.0, order)                # even at level 1 (p = 1 would pass)
    assert not cert3[0, 12] and not cert3[0, order[0][pos:]].any()
    m3 = m.copy()
    m3[0, 0, 19] = 0                                                           # the first hypothesis of the order (lambda 0.60)
    cert4, _ = S27.class_certify(m3, k, [0.1, 0.1], 1.0, order)
    assert not cert4.any()


def test_zero_or_missing_target_means_no_certified_configuration():
    m, k = _random_counts(np.random.default_rng(2), C=3)
    k = np.zeros_like(k)
    order = A1.primary_order(A1.LAMBDA_GRID, n_chains=3)
    for alphas in ([0.0, 0.1], [0.1, 0.0], [None, 0.1], [0.0, 0.0]):
        cert, p = S27.class_certify(m, k, alphas, 1.0, order)
        assert not cert.any() and np.isnan(p).all()
    cert, _ = S27.class_certify(m, k, [0.1, 0.1], 1.0, order)
    assert cert.all()


def test_one_class_reproduces_the_overall_test_of_A1():
    rng = np.random.default_rng(3)
    m = rng.integers(0, 900, size=(18, 20))
    k = np.minimum(m, rng.integers(0, 60, size=(18, 20)))
    order = A1.primary_order(A1.LAMBDA_GRID)
    for alpha in (0.03, 0.08):
        for level in (A1.DELTA_FWER / 54, 0.05):
            cert, _ = S27.class_certify(m[None], k[None], [alpha], level, order)
            ref = A1.fixed_sequence_reject(A1.binom_pvalues(k, m, alpha), order, level)
            assert np.array_equal(cert, ref)


def test_dev_class_targets_hand_example():
    p = np.array([[.9, .1], [.8, .2], [.3, .7], [.6, .4], [.2, .8], [.1, .9]])
    y = np.array([0, 0, 0, 1, 1, 1])                 # argmax: 0 0 1 | 0 1 1 -> class 0 error 1/3, class 1 error 1/3
    t = S27.dev_class_targets(p, y)
    assert t == [pytest.approx(0.8 / 3), pytest.approx(0.8 / 3)]
    y2 = np.array([0, 0, 0, 0, 0, 0])
    assert S27.dev_class_targets(p, y2)[1] is None
    p3 = np.array([[.9, .1], [.8, .2], [.3, .7]])
    assert S27.dev_class_targets(p3, np.array([0, 0, 1])) == [0.0, 0.0]


def test_class_counts_sum_to_the_overall_counts(tmp_path):
    f = tmp_path / "cc_x_seed0.npz"
    _dump(f, 0)
    d = np.load(f)
    yc = d["y_cal"].astype(int)
    acc, err, _ = A1.config_decisions(d["p_exact_cal"], yc, A1.SEED_CAL, 0)
    m_y = np.stack([acc[..., yc == y].sum(-1) for y in (0, 1)])
    k_y = np.stack([err[..., yc == y].sum(-1) for y in (0, 1)])
    assert np.array_equal(m_y.sum(0), acc.sum(-1)) and np.array_equal(k_y.sum(0), err.sum(-1))
    assert (k_y <= m_y).all() and (m_y.sum(0) <= len(yc)).all()


# ----------------------------------------------------------------------------------- criterion
def test_dev_bacc_criterion(tmp_path, monkeypatch):
    rd = tmp_path
    _criterion_file(rd, "sb_ts", SEEDS, 0.80)
    c = S27.dev_bacc_criterion("sb_ts", rd)
    assert c["meets"] is True and c["mean_selected_dev_bacc"] == pytest.approx(0.801) and c["threshold"] == 0.70
    _criterion_file(rd, "sb_ts", SEEDS, 0.69)
    assert S27.dev_bacc_criterion("sb_ts", rd)["meets"] is False
    monkeypatch.setattr(S27, "DEV_BACC_MIN", 0.5)                              # the threshold is inclusive (dyadic values)
    (rd / "cc_sb_ts.json").write_text(json.dumps({"runs": [{"seed": s, "train_info": {"selected_dev_bacc": 0.5}}
                                                           for s in SEEDS]}), encoding="utf-8")
    assert S27.dev_bacc_criterion("sb_ts", rd)["meets"] is True
    monkeypatch.setattr(S27, "DEV_BACC_MIN", 0.5000001)
    assert S27.dev_bacc_criterion("sb_ts", rd)["meets"] is False
    monkeypatch.setattr(S27, "DEV_BACC_MIN", 0.70)
    _criterion_file(rd, "sb_ts", [0, 1], 0.9)
    with pytest.raises(SystemExit, match="seeds of"):
        S27.dev_bacc_criterion("sb_ts", rd)
    with pytest.raises(SystemExit, match="is missing"):
        S27.dev_bacc_criterion("q12_ts", rd)
    # a confirmation tag follows its task
    _criterion_file(rd, "sb_ts", SEEDS, 0.80)
    assert S27.dev_bacc_criterion("sb_ts_cf", rd)["main_tag"] == "sb_ts"
    assert S27.TASK_MAIN_TAG == {"q12_ts": "q12_ts", "q12_ts_cf": "q12_ts", "sb_ts": "sb_ts", "sb_ts_cf": "sb_ts"}


# ----------------------------------------------------------------------------------- statistics
def _dep(cov, cost, cls, risk=0.05, held=True, overall=None, policy="M256"):
    return {"deployed": True, "policy": policy, "lambda": 0.3, "dshot": 0.05, "cal_cov": cov, "cal_cost": cost, "test_cov": cov,
            "test_risk": risk, "test_cost": cost, "test_risk_held_overall_target": held, "class": cls, "overall_cert": overall}


def _cls(n_acc, n_err, n, target):
    return {"n": n, "n_accepted": n_acc, "n_errors_accepted": n_err, "coverage": n_acc / n,
            "error_rate_accepted": (n_err / n_acc) if n_acc else None, "target": target,
            "exceeds_target": (None if not n_acc else bool(n_err / n_acc > target))}


def _ov(cov, cost):
    return {"policy": "M256", "lambda": 0.3, "dshot": 0.05, "cal_cov": cov, "cal_cost": cost, "test_cov": cov, "test_risk": 0.04,
            "test_cost": cost, "held": True}


def _srow(seed, rec256, rec1024=None, n_cert=1, zero=False, a=(0.1, 0.2)):
    rec1024 = rec1024 or rec256
    return {"seed": seed, "alpha_class": {"0": a[0], "1": a[1]}, "alpha_zero_class": zero, "n_certified_class": n_cert,
            "n_certified_overall": 1, "by_budget": {"256": rec256, "1024": rec1024}}


def test_cell_statistics_hand_example():
    und = {"deployed": False, "overall_cert": None}
    rows = [_srow(0, _dep(.60, 256.0, {"0": _cls(60, 3, 100, .1), "1": _cls(20, 6, 50, .2)}, overall=_ov(.70, 256.0))),
            _srow(1, _dep(.50, 200.0, {"0": _cls(50, 8, 100, .1), "1": _cls(0, 0, 50, .2)}, overall=_ov(.55, 256.0))),
            _srow(2, und | {"overall_cert": _ov(.40, 128.0)}, n_cert=0),
            _srow(3, und, n_cert=0, zero=True),
            _srow(4, _dep(.30, 100.0, {"0": _cls(30, 1, 100, .1), "1": _cls(10, 1, 50, .2)}, overall=None))]
    c = S27.summarise_cell(rows, 256)
    assert c["n_seeds"] == 5 and c["n_deployed_class"] == 3 and c["seeds_undeployed_class"] == [2, 3]
    assert c["n_seeds_with_certified_class_configuration"] == 3 and c["n_seeds_alpha_zero_class"] == 1
    assert c["seeds_alpha_zero_class"] == [3] and c["n_deployed_overall_cert"] == 3
    assert c["mean_test_cov_all_seeds_undeployed_as_0"] == pytest.approx(np.mean([.60, .50, 0, 0, .30]))
    assert c["mean_test_cov_deployed"] == pytest.approx(np.mean([.60, .50, .30]))
    assert c["mean_test_cov_overall_cert_all_seeds_undeployed_as_0"] == pytest.approx(np.mean([.70, .55, .40, 0, 0]))
    a = [.60 - .70, .50 - .55, 0 - .40, 0, .30 - 0]
    d = c["test_cov_difference_class_minus_overall_cert"]
    assert d["mean"] == pytest.approx(np.mean(a)) and (d["n_positive"], d["n_negative"], d["n_zero"]) == (1, 3, 1)
    lo, hi = stats.t.interval(0.95, 4, loc=np.mean(a), scale=stats.sem(a))
    assert d["ci95_t"][0] == pytest.approx(lo) and d["ci95_t"][1] == pytest.approx(hi)
    assert c["test_cov_difference_deployed_by_both"]["n_both_deployed"] == 2
    assert c["test_cov_difference_deployed_by_both"]["mean"] == pytest.approx(np.mean([.60 - .70, .50 - .55]))
    assert c["test_shots_difference_deployed_by_both"]["mean"] == pytest.approx(np.mean([0.0, 200 - 256]))
    assert c["policy_counts"] == {"M256": 3, "none": 2}
    k0, k1 = c["class"]["0"], c["class"]["1"]
    assert k0["n_deployed_seeds_class_has_accepted_input"] == 3
    assert k0["error_rate_accepted_mean"] == pytest.approx(np.mean([3 / 60, 8 / 50, 1 / 30]))
    assert k0["n_exceed_target"] == 1                                            # seed 1: 8/50 = 0.16 > 0.1
    assert k1["n_deployed_seeds_class_has_accepted_input"] == 2 and k1["n_deployed_seeds_class_has_no_accepted_input"] == 1
    assert k1["error_rate_accepted_mean"] == pytest.approx(np.mean([6 / 20, 1 / 10])) and k1["n_exceed_target"] == 1
    assert k0["pooled_accepted"] == 60 + 50 + 30 and k0["pooled_errors_accepted"] == 3 + 8 + 1
    assert k1["target_mean_all_seeds"] == pytest.approx(0.2) and k0["target_mean_same_seeds"] == pytest.approx(0.1)


def test_reading_rule_branches():
    base = {"n_seeds": 5, "n_deployed_class": 5}
    assert S27.reading_branch(base) == "all_deployed"
    assert S27.reading_branch({"n_seeds": 5, "n_deployed_class": 3}) == "partial"
    assert S27.reading_branch({"n_seeds": 5, "n_deployed_class": 0}) == "none_deployed"
    assert set(S27.READING) == {"all_deployed", "partial", "none_deployed"}
    und = {"deployed": False, "overall_cert": None}
    rows = [_srow(0, und), _srow(1, und)]
    out = S27.summarise(rows)
    assert out["reading_rule"]["branch"] == "none_deployed" and out["reading_rule"]["n_deployed"] == 0
    assert set(out["by_budget"]) == {"256", "1024"}


# ----------------------------------------------------------------------------------- frozen files
def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s27_classwise_certificate" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before
    assert S27.PLAN_SHA256 == "56aaf207794b11a4ca6eb741ac50b5af1897f051fe9080a2eb397831c055de4b"
    assert _sha(ROOT / S27.PLAN_REL) == S27.PLAN_SHA256


# ----------------------------------------------------------------------------------- end to end
def _hand_chain(p_row, order_row, level):
    rej = np.zeros(len(p_row), dtype=bool)
    for idx in order_row:
        if p_row[idx] <= level:        # NaN never passes
            rej[idx] = True
        else:
            break
    return rej


def test_end_to_end_values_equal_an_independent_recomputation(stored, tmp_path):
    od = tmp_path / "out"
    assert "regression" in _run(stored, od, "--checks-only") and not od.exists()
    crit = _run(stored, od, "--criterion-only")
    assert crit["criterion"]["meets"] is True and not od.exists()
    out = _run(stored, od)
    outp = od / "cc_s27_classwise_certificate_sb_ts.json"
    blob = json.loads(outp.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    reg = blob["regression"]
    for k in ("overall_target_path_equals_stored_S8_fs_d54", "class_counts_sum_to_overall_counts",
              "test_decisions_equal_select_and_deploy"):
        assert reg[k]["pass"] is True
    assert reg["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert blob["provenance"]["plan_sha256"] == S27.PLAN_SHA256 and blob["config"]["criterion"]["meets"] is True
    assert set(blob["provenance"]["stored_file_sha256"]) == {"cc_s8_fs_levels_sb_ts.json", "cc_sb_ts.json"}
    order = A1.primary_order(A1.LAMBDA_GRID)
    level = A1.DELTA_FWER / 54
    deployed_any = 0
    for row in blob["per_seed"]:
        s = row["seed"]
        d = np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz")
        pc, pt, yc, yt = d["p_exact_cal"], d["p_exact_test"], d["y_cal"].astype(int), d["y_test"].astype(int)
        pd_, yd = d["p_exact_dev"], d["y_dev"].astype(int)
        alpha_y = [0.8 * float((pd_.argmax(1)[yd == y] != y).mean()) for y in (0, 1)]
        assert row["alpha_class"] == {"0": alpha_y[0], "1": alpha_y[1]}
        acc, err, cost = A1.config_decisions(pc, yc, A1.SEED_CAL, s)
        P = []
        for y, al in zip((0, 1), alpha_y):
            m = (acc & (yc == y)).sum(-1)
            k = (err & (yc == y)).sum(-1)
            P.append(np.where(m > 0, binom.cdf(k, np.maximum(m, 1), al), np.nan))
        p = np.maximum(P[0], P[1])
        p = np.where(np.isnan(P[0]) | np.isnan(P[1]), np.nan, p)
        cert = np.stack([_hand_chain(p[c], order[c], level) for c in range(18)])
        assert row["n_certified_class"] == int(cert.sum())
        assert row["chain_prefix_len_class"] == {A1.CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(18)}
        assert row["n_cal_class"] == {"0": int((yc == 0).sum()), "1": int((yc == 1).sum())}
        m_tot = acc.sum(-1)
        for B in (256, 1024):
            cands = [(c, h) for c in range(18) for h in range(20) if cert[c, h] and cost[c, h] <= B + 1e-9]
            got = row["by_budget"][str(B)]
            if not cands:
                assert got["deployed"] is False
                continue
            deployed_any += 1
            best = max(m_tot[c, h] for c, h in cands)
            c, h = next((c, h) for c, h in cands if m_tot[c, h] == best)
            pol = A1.POLICIES[c // 3]
            assert got["deployed"] and got["policy"] == pol and got["lambda"] == float(A1.LAMBDA_GRID[h])
            assert got["cal_cov"] == best / len(yc)
            a_t, pr_t, cost_t = S14.test_decisions(pt, pol, float(A1.LAMBDA_GRID[h]), float(A1.DSHOT_GRID[c % 3]), s)
            assert got["test_cov"] == float(a_t.mean()) and got["test_cost"] == cost_t
            for y in (0, 1):
                sel = a_t & (yt == y)
                cw = got["class"][str(y)]
                assert cw["n_accepted"] == int(sel.sum()) and cw["n_errors_accepted"] == int((sel & (pr_t != yt)).sum())
                if sel.any():
                    assert cw["error_rate_accepted"] == (sel & (pr_t != yt)).sum() / sel.sum()
                    assert cw["exceeds_target"] == bool(cw["error_rate_accepted"] > alpha_y[y])
                else:
                    assert cw["error_rate_accepted"] is None and cw["exceeds_target"] is None
    assert deployed_any > 0                                                      # the synthetic data are not vacuous
    sm = blob["summary"]["by_budget"]["256"]
    cov = [r["by_budget"]["256"]["test_cov"] if r["by_budget"]["256"]["deployed"] else 0.0 for r in blob["per_seed"]]
    assert sm["mean_test_cov_all_seeds_undeployed_as_0"] == pytest.approx(np.mean(cov), abs=1e-15)
    assert blob["summary"]["reading_rule"]["branch"] == S27.reading_branch(sm)
    assert out["summary"]["n_seeds"] == len(SEEDS)
    b1 = outp.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od)
    assert outp.read_bytes() == b1


@pytest.mark.parametrize("which", ["budget", "ncert", "prefix", "alpha"])
def test_tampered_stored_overall_grid_aborts_without_output(stored, tmp_path, which):
    rd = _copy(stored, tmp_path)
    pth = rd / "cc_s8_fs_levels_sb_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    row = st["per_seed"][0]
    proc = row["procedures"]["fs_d54"]
    if which == "budget":
        tgt = next(b for b in proc["by_budget"].values() if b)
        tgt["cal_cov"] += 1e-9
    elif which == "ncert":
        proc["n_certified"] += 1
    elif which == "prefix":
        k = next(iter(proc["chain_prefix_len"]))
        proc["chain_prefix_len"][k] += 1
    else:
        row["alpha"] += 1e-9
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        _run(rd, od)
    assert not od.exists() or not list(od.iterdir())


def test_task_below_the_criterion_is_refused_without_a_statistic(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    _criterion_file(rd, "sb_ts", SEEDS, 0.60)
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="criterion .* is not met"):
        _run(rd, od)
    assert not od.exists()
    info = _run(rd, od, "--criterion-only")
    assert info["criterion"]["meets"] is False and not od.exists()


def test_missing_inputs_and_seed_mismatches_refuse(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    (rd / "instances" / "cc_sb_ts_seed1.npz").unlink()
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        _run(rd, tmp_path / "o1")
    rd2 = _copy(stored, tmp_path, "res2")
    (rd2 / "cc_s8_fs_levels_sb_ts.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        _run(rd2, tmp_path / "o2")
    rd3 = _copy(stored, tmp_path, "res3")
    pth = rd3 / "cc_s8_fs_levels_sb_ts.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["per_seed"][0]["seed"] = 77
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="stored seeds .* differ"):
        _run(rd3, tmp_path / "o3")


def test_plan_hash_frozen_hash_and_memory_refusals(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(S27, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED: plan file SHA-256"):
        _run(stored, tmp_path / "o1")
    monkeypatch.undo()
    monkeypatch.setitem(S27.TAG_SEEDS, "sb_ts", SEEDS)
    bad = dict(S17.FROZEN_EXPECTED)
    bad["cc_e2_heterogeneity.py"] = "0" * 64
    monkeypatch.setattr(S17, "FROZEN_EXPECTED", bad)
    with pytest.raises(SystemExit, match="REFUSED: a frozen file differs"):
        _run(stored, tmp_path / "o2")
    monkeypatch.undo()
    monkeypatch.setitem(S27.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setattr(S27, "free_memory_gb", lambda: 0.1)
    with pytest.raises(SystemExit, match="free memory"):
        S27.main(["--tag", "sb_ts", "--results-dir", str(stored), "--out-dir", str(tmp_path / "o3")])
    assert not any((tmp_path / n).exists() for n in ("o1", "o2", "o3"))


def test_worker_pool_gives_the_same_numbers_as_inline(stored, tmp_path):
    a = _run(stored, tmp_path / "inline")
    b = _run(stored, tmp_path / "pool", workers="2")
    assert a["per_seed"] == b["per_seed"] and a["summary"] == b["summary"]
    assert b["config"]["workers"] == 2 and a["config"]["workers"] == 1


def test_third_dataset_tag_registered_by_a_runner(stored, tmp_path, monkeypatch):
    rd = _copy(stored, tmp_path)
    for f in list(rd.glob("*sb_ts*.json")) + list((rd / "instances").glob("*sb_ts*.npz")):
        f.rename(f.with_name(f.name.replace("sb_ts", "mg_ts")))
    monkeypatch.setitem(S27.TAG_SEEDS, "mg_ts", SEEDS)
    monkeypatch.setitem(S27.TASK_MAIN_TAG, "mg_ts", "mg_ts")
    out = _run(rd, tmp_path / "out", tag="mg_ts")
    assert out["config"]["tag"] == "mg_ts" and out["summary"]["n_seeds"] == len(SEEDS)
    assert (tmp_path / "out" / "cc_s27_classwise_certificate_mg_ts.json").exists()
