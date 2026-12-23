# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s30_stage_risk.py (S30, plan v15 section 2 and section 4).

Synthetic dumps and stored files built by the project's own S6 / S8 / S11 functions only (no real result file is read):
  * stage index from the ladder's shots; stage decomposition sums to the accepted, error and deferred totals and to the test size;
    the stage counts equal S6.deploy_record's stop_stage_accepted / stop_stage_not_accepted
  * Clopper-Pearson interval against scipy's exact binomial interval; pooled table against a hand example (shares, rates,
    abar, abar_w, a stage without acceptance, the 30-input seed mean and its "no value" case, exact boundary comparison)
  * the plan section 5 condition (holds, fails on either table, not-applicable table (na)) and the fixed sentence
  * end to end: output once, refusal to overwrite, --checks-only writes nothing, values equal an independent recomputation,
    tampered stored values abort without output, worker pool equals inline, plan-hash refusal, runner registration of mg_ts,
    importing changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_e2_heterogeneity as E2  # noqa: E402
import cc_s6_early_deferral as S6  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s11_fine_fixed as S11  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s30_stage_risk as S30  # noqa: E402

SEEDS = [0, 1, 2]
N = (400, 1500, 1200)                      # dev, cal, test sizes of the synthetic dumps


def _dump(path: Path, s: int):
    rng = np.random.default_rng(700 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        q = np.where(rng.random(m) < 0.55, rng.beta(0.15, 0.15, m), rng.uniform(0.25, 0.75, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _write(path: Path, rows):
    path.write_text(json.dumps({"per_seed": rows}, default=float), encoding="utf-8")


def _make_inputs(root: Path, tag: str, seeds):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    s6, s8, s11 = [], [], []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            s6.append(S6.analyse_seed(d))
            s11.append(S11.analyse_seed(d, regression_only=True))
            s8.append(S8.analyse_seed(d, procs=("fs_d54",)))
    _write(rd / f"cc_s6_early_deferral_{tag}.json", s6)
    _write(rd / f"cc_s11_fine_fixed_{tag}.json", s11)
    _write(rd / f"cc_s8_fs_levels_{tag}.json", s8)
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s30"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S30.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setitem(S30.TAG_SEEDS, "q12_ts", SEEDS)


def _run(rd, od, *extra, tag="sb_ts", workers="1"):
    return S30.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra])


def _synth(n, seed):
    rng = np.random.default_rng(seed)
    q = np.where(rng.random(n) < 0.5, rng.beta(0.12, 0.12, n), rng.uniform(0.2, 0.8, n)).clip(1e-6, 1 - 1e-6)
    return np.stack([1 - q, q], 1), (rng.random(n) < q).astype(int)


# ------------------------------------------------------------------------------------- pure helpers
def test_stage_index():
    assert list(S30.stage_index([64, 128, 256, 512, 1024, 64.0])) == [1, 2, 3, 4, 5, 1]
    with pytest.raises(SystemExit):
        S30.stage_index([96])


def test_stage_decomposition_sums_and_s6_counts():
    p, y = _synth(3000, 11)
    traj = E2.ladder_sim(p, np.random.default_rng(5))
    for lam, dsh in ((0.1, 0.05), (0.4, 0.01), (0.02, 0.1), (0.9, 0.1)):
        acc, pred, sh = E2.ladder_decide(traj, lam, dsh)
        c = S30.stage_counts(acc, pred, sh, y)
        assert sum(c["n_acc"]) == int(acc.sum())
        assert sum(c["n_err"]) == int((acc & (pred != y)).sum())
        assert sum(c["n_def"]) == int((~acc).sum())
        assert sum(c["n_acc"]) + sum(c["n_def"]) == len(y)
        assert all(e <= a for e, a in zip(c["n_err"], c["n_acc"]))
        rec = S6.deploy_record(acc, pred, sh, y, 0.1)
        assert c["n_acc"] == [rec["stop_stage_accepted"][str(M)] for M in S30.STAGES]
        assert c["n_def"] == [rec["stop_stage_not_accepted"][str(M)] for M in S30.STAGES]
        # unresolved inputs sit in n_def(5) together with last-stage deferrals
        assert c["n_def"][4] == rec["n_not_accepted_at_last_stage"]


def test_cp95_matches_scipy_exact():
    for x, n in ((0, 10), (3, 10), (10, 10), (7, 250), (1, 1)):
        ci = stats.binomtest(x, n).proportion_ci(confidence_level=0.95, method="exact")
        lo, hi = S30.cp95(x, n)
        assert lo == pytest.approx(ci.low, abs=1e-12) and hi == pytest.approx(ci.high, abs=1e-12)
    assert S30.cp95(0, 0) is None


def _entry(seed, alpha, n_acc, n_err, n_def, risk=None):
    return {"seed": seed, "alpha": alpha, "counts": {"n_acc": n_acc, "n_err": n_err, "n_def": n_def}, "test_risk": risk}


def test_pooled_block_hand_example():
    e = [_entry(0, 0.1, [40, 20, 0, 5, 1], [2, 2, 0, 1, 0], [1, 1, 1, 1, 9], 0.06),
         _entry(1, 0.2, [60, 10, 0, 35, 0], [3, 3, 0, 9, 0], [0, 0, 0, 0, 3], 0.14)]
    b = S30.pooled_block(e, seed_means=True)
    st = b["stages"]
    assert b["n_seeds"] == 2 and b["n_acc_total"] == 171 and b["n_err_total"] == 20
    assert b["alpha_mean"] == pytest.approx(0.15)
    assert st[0]["n_acc"] == 100 and st[0]["share_of_accepted"] == pytest.approx(100 / 171)
    assert st[0]["pooled_error_rate"] == pytest.approx(0.05)
    assert st[0]["alpha_mean_weighted_by_n_acc"] == pytest.approx((40 * 0.1 + 60 * 0.2) / 100)
    assert st[0]["criterion_min_alpha_mean"] == pytest.approx(0.15)
    assert st[0]["pooled_rate_le_criterion_exact"] is True
    assert st[2]["n_acc"] == 0 and st[2]["pooled_error_rate"] is None and st[2]["pooled_rate_le_criterion_exact"] is None
    # stage 4: 10 / 40 = 0.25 > min(0.15, (5*0.1 + 35*0.2)/40)
    assert st[3]["pooled_rate_le_criterion_exact"] is False
    # 30-input seed means: stage 1 both seeds, stage 2 none, stage 4 only seed 1
    assert st[0]["seed_mean_ge30"]["n_seeds"] == 2
    assert st[0]["seed_mean_ge30"]["mean_error_rate"] == pytest.approx((2 / 40 + 3 / 60) / 2)
    assert st[1]["seed_mean_ge30"]["mean_error_rate"] is None and "no value" in st[1]["seed_mean_ge30"]["status"]
    assert st[3]["seed_mean_ge30"]["seeds"] == [1] and st[3]["seed_mean_ge30"]["mean_alpha_same_seeds"] == pytest.approx(0.2)
    assert b["overall_pooled_selective_risk"] == pytest.approx(20 / 171)
    assert b["overall_seed_mean_test_risk"] == pytest.approx(0.1)
    assert "seed_mean_ge30" not in S30.pooled_block(e, seed_means=False)["stages"][0]
    assert S30.pooled_block([], seed_means=True)["status"].startswith("not applicable")


def test_exact_boundary_comparison():
    # alpha 0.1 is not exactly 1/10 in binary; 1 error in 10 accepted is compared with the stored float exactly
    e = [_entry(0, 0.1, [10, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0])]
    st = S30.pooled_block(e, seed_means=False)["stages"][0]
    assert st["pooled_rate_le_criterion_exact"] == (Fraction(1, 10) <= Fraction(0.1))
    a = 0.375                                                      # exactly representable
    e = [_entry(0, a, [8, 0, 0, 0, 0], [3, 0, 0, 0, 0], [0, 0, 0, 0, 0])]
    assert S30.pooled_block(e, seed_means=False)["stages"][0]["pooled_rate_le_criterion_exact"] is True
    e = [_entry(0, a, [8, 0, 0, 0, 0], [4, 0, 0, 0, 0], [0, 0, 0, 0, 0])]
    assert S30.pooled_block(e, seed_means=False)["stages"][0]["pooled_rate_le_criterion_exact"] is False


def _summary(ga_entries, na_entries):
    ga = S30.pooled_block(ga_entries, seed_means=True)
    na = {str(B): S30.pooled_block(na_entries if B == 256 else [], seed_means=False) for B in S30.JOINT_BUDGETS}
    return {"summary": {"ga": ga, "na": na}}


def test_condition_rule():
    good = [_entry(0, 0.2, [50, 20, 10, 5, 5], [1, 1, 1, 0, 0], [0] * 5), _entry(1, 0.2, [50, 20, 10, 5, 5], [1, 1, 1, 0, 0], [0] * 5)]
    zero_stage = [_entry(0, 0.2, [50, 20, 10, 5, 0], [1, 1, 1, 0, 0], [0] * 5)]
    high = [_entry(0, 0.2, [50, 20, 10, 5, 5], [1, 1, 1, 0, 3], [0] * 5)]
    na_good = [_entry(0, 0.2, [30, 0, 4, 0, 0], [1, 0, 0, 0, 0], [0] * 5)]
    na_bad = [_entry(0, 0.2, [30, 0, 4, 0, 0], [1, 0, 2, 0, 0], [0] * 5)]
    ok = S30.condition({"q12_ts": _summary(good, na_good), "sb_ts": _summary(good, na_good)})
    assert ok["holds"] and ok["sentence"] == S30.SENTENCE
    assert S30.SENTENCE.startswith("On the main seeds of credit card and Spambase, the pooled error rate")
    for bad in ({"q12_ts": _summary(zero_stage, na_good), "sb_ts": _summary(good, na_good)},
                {"q12_ts": _summary(good, na_good), "sb_ts": _summary(high, na_good)},
                {"q12_ts": _summary(good, na_bad), "sb_ts": _summary(good, na_good)}):
        r = S30.condition(bad)
        assert not r["holds"] and r["sentence"] is None
    vac = S30.condition({"q12_ts": _summary(good, []), "sb_ts": _summary(good, na_good)})
    assert vac["holds"] and "vacuously" in vac["per_tag"]["q12_ts"]["na_B256_status"]
    with pytest.raises(ValueError):
        S30.condition({"q12_ts": _summary(good, na_good)})


# ------------------------------------------------------------------------------------- end to end
def _independent(rd, tag, seeds):
    """Stage counts recomputed without the script (target (ga) from the stored S11 configuration, (na) from stored S8)."""
    s11 = {r["seed"]: r for r in json.loads((rd / f"cc_s11_fine_fixed_{tag}.json").read_text())["per_seed"]}
    s8 = {r["seed"]: r for r in json.loads((rd / f"cc_s8_fs_levels_{tag}.json").read_text())["per_seed"]}
    out = {}
    for s in seeds:
        with np.load(rd / "instances" / f"cc_{tag}_seed{s}.npz") as d:
            pt, yt = np.asarray(d["p_exact_test"]), d["y_test"].astype(int)
        lad = s11[s]["ladder"]
        ga = None
        if lad["certified"]:
            traj = E2.ladder_sim(pt, np.random.default_rng(2000 + s))
            acc, pred, sh = E2.ladder_decide(traj, lad["lambda"], lad["dshot"])
            ga = [[int((acc & (sh == M)).sum()) for M in S30.STAGES], [int((acc & (sh == M) & (pred != yt)).sum())
                                                                      for M in S30.STAGES]]
        na = {}
        for B in S30.JOINT_BUDGETS:
            dep = s8[s]["procedures"]["fs_d54"]["by_budget"][str(B)]
            if dep and dep["policy"] == "ladder":
                acc, pred, sh = A1.ladder_decide(A1.ladder_sim(pt, np.random.default_rng(2000 + s)), dep["lambda"], dep["dshot"])
                na[str(B)] = [int((acc & (sh == M) & (pred != yt)).sum()) for M in S30.STAGES]
        out[s] = (ga, na)
    return out


def test_end_to_end(stored, tmp_path):
    od = tmp_path / "out"
    r = _run(stored, od, "--checks-only")
    assert r["regression"]["ga_stage_counts_equal_stored_S6_E"]["pass"]
    assert not od.exists() or not any(od.iterdir())
    out = _run(stored, od)
    p = od / "cc_s30_stage_risk_sb_ts.json"
    assert p.exists()
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert blob["provenance"]["plan_sha256"] == S30.PLAN_SHA256
    with pytest.raises(SystemExit):
        _run(stored, od)
    ind = _independent(stored, "sb_ts", SEEDS)
    n_na = 0
    for r in blob["per_seed"]:
        ga, na = ind[r["seed"]]
        if ga is not None:
            assert r["ga"]["counts"]["n_acc"] == ga[0] and r["ga"]["counts"]["n_err"] == ga[1]
        for B in S30.JOINT_BUDGETS:
            if str(B) in na:
                n_na += 1
                assert r["na"][str(B)]["counts"]["n_err"] == na[str(B)]
            else:
                assert r["na"][str(B)] is None
    assert n_na > 0, "the synthetic inputs must exercise table (na)"
    s = out["summary"]["ga"]
    assert sum(st["n_acc"] for st in s["stages"]) == s["n_acc_total"]
    assert s["n_test_total"] == s["n_seeds"] * N[2]
    # label writes a separate file
    _run(stored, od, "--label", "rerun")
    assert (od / "cc_s30_stage_risk_sb_ts_rerun.json").exists()


@pytest.mark.parametrize("what", ["s11_risk", "s6_stage", "s8_cov"])
def test_tampered_stored_inputs_abort_without_output(stored, tmp_path, what):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    if what == "s11_risk":
        f = rd / "cc_s11_fine_fixed_sb_ts.json"
        b = json.loads(f.read_text())
        b["per_seed"][0]["ladder"]["test_risk"] = b["per_seed"][0]["ladder"].get("test_risk", 0.0) + 1e-9
    elif what == "s6_stage":
        f = rd / "cc_s6_early_deferral_sb_ts.json"
        b = json.loads(f.read_text())
        E = b["per_seed"][1]["policies"]["E"]
        E["stop_stage_accepted"]["64"] += 1
    else:
        f = rd / "cc_s8_fs_levels_sb_ts.json"
        b = json.loads(f.read_text())
        hit = False
        for r in b["per_seed"]:
            for B in ("256", "512", "1024"):
                x = r["procedures"]["fs_d54"]["by_budget"][B]
                if x and x["policy"] == "ladder" and not hit:
                    x["test_cov"] += 1e-15 if x["test_cov"] < 1 else -1e-15
                    hit = True
        assert hit
    f.write_text(json.dumps(b), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit):
        _run(rd, od)
    assert not (od / "cc_s30_stage_risk_sb_ts.json").exists()


def test_worker_pool_equals_inline(stored, tmp_path):
    a = _run(stored, tmp_path / "a", workers="1")
    b = _run(stored, tmp_path / "b", workers="2")
    assert a["summary"] == b["summary"] and a["per_seed"] == b["per_seed"]


def test_plan_hash_refusal(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(S30, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        _run(stored, tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_runner_registers_third_tag(stored, tmp_path, monkeypatch):
    import run_s29_s31 as RUN
    rd = tmp_path / "res3"
    (rd / "instances").mkdir(parents=True)
    for s in SEEDS:
        shutil.copy(stored / "instances" / f"cc_sb_ts_seed{s}.npz", rd / "instances" / f"cc_mg_ts_seed{s}.npz")
    for stem in ("cc_s6_early_deferral", "cc_s11_fine_fixed", "cc_s8_fs_levels"):
        shutil.copy(stored / f"{stem}_sb_ts.json", rd / f"{stem}_mg_ts.json")
    monkeypatch.setattr(RUN, "THIRD_SEEDS", SEEDS)
    monkeypatch.delitem(S30.TAG_SEEDS, "mg_ts", raising=False)
    monkeypatch.delitem(S30.DATASET, "mg_ts", raising=False)
    RUN.register(S30)
    assert S30.TAG_SEEDS["mg_ts"] == SEEDS and S30.DATASET["mg_ts"] == "mg"
    out = _run(rd, tmp_path / "o3", tag="mg_ts")
    assert out["config"]["role"].startswith("third dataset")
    ref = _run(stored, tmp_path / "o4")
    assert out["summary"] == ref["summary"]


def test_import_changes_no_frozen_file():
    assert all(v["match"] for v in S17.frozen_state().values())
    assert S30.PLAN_SHA256 == "e7df56e7a9242bbbd05deffc5569f7db2efdfa3bb765d5dcf399729e401cc4b3"
