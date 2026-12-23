# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s38_calibration_budget.py (S38, plan v18 section 4 and section 6).

Synthetic arrays and dumps only; the stored S8 input of the end-to-end tests is built by the project's own function on synthetic
dumps (no real result file is read).
  * the shared record's prefix structure (fixed M reads the cumulative count at that time) and its counts follow Bin(M, p) in
    mean and variance; the truncated ladders (R = 128 two stages, R = 256 three stages) decide at delta_shot / stages
  * subsample_bin: size, class-1 count, reproducibility, the same rows as S35.partition_bin's calibration indices under S35's key,
    the infeasible-count redraw
  * chains per cell (3, 9, 12, 18) and levels (delta/9, delta/27, delta/36, delta/54), the references; the n cells (empty above
    the split, the split itself once without redraw); B* and the R38-1 cells; the R38-2 selection
  * end to end: checks-only writes nothing, a full run writes once and refuses a second time, a tampered stored S8 value aborts
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s35_resplit as S35  # noqa: E402
import cc_s36_fallback as S36  # noqa: E402
import cc_s38_calibration_budget as S38  # noqa: E402
from cc_risk_control import cp_bounds, margin_interval  # noqa: E402

LAM, DSH, DELTA = A1.LAMBDA_GRID, A1.DSHOT_GRID, A1.DELTA_FWER


def _dump(path: Path, s: int, n=(300, 1000, 600)):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        q = np.where(rng.random(m) < 0.55, rng.beta(0.15, 0.15, m), rng.uniform(0.25, 0.75, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


# ------------------------------------------------------------------------------------- shared record
def test_shared_record_prefix_follows_binomial():
    N, pg = 200_000, 0.3
    p = np.tile([[1 - pg, pg]], (N, 1))
    traj = A1.ladder_sim(p, np.random.default_rng(38))
    for j, M in enumerate(S38.STAGES):
        k = traj[j]
        mu, var = M * pg, M * pg * (1 - pg)
        assert abs(k.mean() - mu) <= 4 * np.sqrt(var / N)
        kurt = 3 + (1 - 6 * pg * (1 - pg)) / var                      # binomial kurtosis
        assert abs(k.var(ddof=1) - var) <= 4 * var * np.sqrt((kurt - 1) / N)
        if j:
            assert np.all(k >= traj[j - 1]) and np.all(k - traj[j - 1] <= M - S38.STAGES[j - 1])


def test_shared_decisions_prefix_structure(tmp_path):
    _dump(tmp_path / "d.npz", 1)
    d = np.load(tmp_path / "d.npz")
    pc, yc = d["p_exact_cal"], d["y_cal"].astype(int)
    sh = S38.shared_decisions(pc, yc, 1)
    traj = sh["traj"]
    for M in S38.STAGES:
        x = sh["policies"][f"M{M}"]
        for j, dsh in enumerate(DSH):
            for h in (0, 7, 19):
                a, pred = A1.fixed_decide(traj[S38.STAGES.index(M)], M, LAM[h], dsh)
                assert np.array_equal(x["acc"][j, h], a) and np.array_equal(x["err"][j, h], a & (pred != yc))
    acc, err, cost = A1.config_decisions(pc, yc, A1.SEED_CAL, 1)
    assert np.array_equal(sh["policies"]["M64"]["acc"], acc[:3]) and np.array_equal(sh["policies"]["ladder"]["err"], err[15:])
    assert np.array_equal(sh["policies"]["ladder"]["shots"].mean(-1), cost[15:])
    c = S38.counts(sh, ["M64", "M128", "L2s"])
    assert c["m"].shape == (9, 20) and np.all(c["cost"][:3] == 64) and np.all(c["cost"][3:6] == 128)
    assert np.all((c["cost"][6:] >= 64) & (c["cost"][6:] <= 128))


def _decide_direct(traj, lam, dsh, stages):
    n = len(traj[0])
    acc, pred = np.zeros(n, bool), np.zeros(n, np.int8)
    shots, done = np.full(n, float(stages[-1])), np.zeros(n, bool)
    for M, k in zip(stages, traj):
        lo, hi = cp_bounds(k, M, dsh / len(stages))
        und, ove = margin_interval(lo, hi)
        a = (~done) & (und > lam)
        d = (~done) & (ove < lam)
        acc[a] = True
        pred[a] = (k[a] / M >= 0.5).astype(np.int8)
        shots[a | d] = M
        done |= a | d
    return acc, pred, shots


@pytest.mark.parametrize("name", ["L2s", "L3s"])
def test_truncated_ladders(tmp_path, name):
    _dump(tmp_path / "d.npz", 2)
    d = np.load(tmp_path / "d.npz")
    pc, yc = d["p_exact_cal"], d["y_cal"].astype(int)
    sh = S38.shared_decisions(pc, yc, 2)
    st = S38.TRUNCATED[name]
    for j, dsh in enumerate(DSH):
        for h in range(0, 20, 3):
            a, pred, shots = _decide_direct(sh["traj"][:len(st)], LAM[h], dsh, st)
            x = sh["policies"][name]
            assert np.array_equal(x["acc"][j, h], a) and np.array_equal(x["err"][j, h], a & (pred != yc))
            assert np.array_equal(x["shots"][j, h], shots.astype(np.int16))
    assert set(np.unique(sh["policies"][name]["shots"])) <= set(st)


# ------------------------------------------------------------------------------------- subsample_bin
def test_subsample_bin():
    rng = np.random.default_rng(4)
    y = (rng.random(1500) < 0.4).astype(int)
    for n in (390, 500, 1000):
        rows, c1, extra = S38.subsample_bin(y, n, [38001, 1, 3, 0, n])
        assert len(rows) == n and len(np.unique(rows)) == n and int(y[rows].sum()) == c1 and extra == 0
        rows2, c12, _ = S38.subsample_bin(y, n, [38001, 1, 3, 0, n])
        assert np.array_equal(rows, rows2) and c1 == c12
        rows3, _c, _ = S38.subsample_bin(y, n, [38001, 1, 3, 1, n])
        assert not np.array_equal(np.sort(rows), np.sort(rows3))
    for g, s, r in ((0, 0, 0), (2, 7, 9), (1, 19, 4)):
        cal, _test, info = S35.partition_bin(y, 500, g, s, r)
        rows, c1, _ = S38.subsample_bin(y, 500, [S35.DESIGN_KEY["bin"], g, s, r])
        assert np.array_equal(rows, cal) and c1 == info["c1"]
    y_small = np.array([1] + [0] * 9)
    seen_extra = 0
    for r in range(200):
        rows, c1, extra = S38.subsample_bin(y_small, 9, [5, r])
        assert c1 <= 1 and len(rows) == 9 and int(y_small[rows].sum()) == c1
        seen_extra += extra
    assert seen_extra > 0
    with pytest.raises(SystemExit):
        S38.subsample_bin(y_small, 11, [5, 0])


# ------------------------------------------------------------------------------------- cells, levels, rules
def test_cells_chains_and_levels():
    assert S38.N_CHAINS == {64: 3, 128: 9, 256: 12, 1024: 18}
    assert S38.CHAIN_LEVEL == {64: DELTA / 9, 128: DELTA / 27, 256: DELTA / 36, 1024: DELTA / 54}
    assert S38.BONF_LEVEL == {64: DELTA / 180, 128: DELTA / 540, 256: DELTA / 720, 1024: DELTA / 1080}
    assert {R: S38.cell_budgets(R) for R in S38.R_LIST} == {64: [64], 128: [64, 128], 256: [64, 128, 256],
                                                           1024: [64, 128, 256, 512, 1024]}
    rng = np.random.default_rng(6)
    for R in S38.R_LIST:
        C = S38.N_CHAINS[R]
        p = np.where(rng.random((C, 20)) < 0.5, rng.random((C, 20)) * 0.01, rng.random((C, 20)))
        cr = S38.certify_cell(p, R)
        assert np.array_equal(cr["fs"], A1.fixed_sequence_reject(p, A1.primary_order(LAM, n_chains=C), DELTA / (3 * C)))
        assert not (cr["bonf"] & ~cr["fb0"]).any()                     # the uniform fallback contains Bonferroni
        assert len(S38.chain_labels(S38.CELL_POLICIES[R])) == C


def test_n_cells_and_total_shots():
    assert S38.n_cells(1500) == {"390": "redraw", "500": "redraw", "1000": "redraw", "1500": "same_as_full",
                                 "3000": "empty", "full": "full"}
    assert set(S38.n_cells(10000).values()) == {"redraw", "full"}
    assert S38.n_cells(6000)["3000"] == "redraw"
    assert S38.total_shots("390", 256, 10000) == 99840 and S38.total_shots("full", 1024, 1500) == 1536000


def test_b_star_and_r38_1_cells():
    assert [S38.b_star(R) for R in S38.R_LIST] == [64, 128, 256, 256]
    for n_cal in (10000, 6000, 1500):
        keys = S38.r38_1_keys(S38.n_cells(n_cal), n_cal)
        assert keys == ["n=390|R=64|B=64", "n=390|R=128|B=128", "n=390|R=256|B=256", "n=500|R=64|B=64",
                        "n=500|R=128|B=128", "n=1000|R=64|B=64", "n=1500|R=64|B=64"]


def _fake_summary(cells, ref=0.8, n_seeds=20):
    out = {"n_seeds": n_seeds, "reference_b": {"summary": {"mean": ref}}, "cells": {}}
    for (n, R, cov, alldep, shots) in cells:
        out["cells"][f"n={n}|R={R}|B={S38.b_star(R)}"] = {
            "empty": False, "same_as_full": False, "is_b_star": True, "R": R, "test_cov": {"mean": cov},
            "n_seeds_all_redraws_deployed": alldep, "total_calibration_shots": shots}
        out["cells"][f"n={n}|R={R}|B=32"] = {"empty": False, "same_as_full": False, "is_b_star": False, "R": R,
                                             "test_cov": {"mean": 1.0}, "n_seeds_all_redraws_deployed": 20,
                                             "total_calibration_shots": 1}
    return out


def test_r38_2_selection():
    s = _fake_summary([(390, 64, 0.73, 20, 24960), (1000, 64, 0.77, 20, 64000), (500, 128, 0.79, 19, 64000),
                       (390, 256, 0.79, 20, 99840), ("full", 1024, 0.80, 20, 10 ** 7)])
    r = S38.r38_2_select(s, 0.95)
    assert r["cell"] == "n=1000|R=64|B=64" and r["total_calibration_shots"] == 64000 and not r["none"]
    assert S38.r38_2_select(s, 0.975)["cell"] == "n=390|R=256|B=256"
    assert S38.r38_2_select(s, 0.90)["cell"] == "n=390|R=64|B=64"
    tie = _fake_summary([(1000, 64, 0.79, 20, 64000), (500, 128, 0.79, 20, 64000)])
    assert S38.r38_2_select(tie, 0.95)["cell"] == "n=1000|R=64|B=64"                    # same shots: the smaller R
    none = _fake_summary([(390, 64, 0.5, 20, 24960), (500, 64, 0.79, 3, 32000)])
    r = S38.r38_2_select(none, 0.95)
    assert r["none"] and r["cell"] is None and r["smallest_cell_meeting_ii_only"] == "n=390|R=64|B=64"


# ------------------------------------------------------------------------------------- end to end
def _make_inputs(root: Path, tag: str, seeds):
    inst = root / "instances"
    inst.mkdir(parents=True)
    rows = []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        rows.append(json.loads(json.dumps(S8.analyse_seed(np.load(f), procs=("fs_d54",)), allow_nan=False)))
    (root / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": rows}), encoding="utf-8")


@pytest.fixture(scope="module")
def e2e_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("s38_inputs")
    _make_inputs(root, "mg_ts", [0, 1])
    return root


def test_end_to_end(e2e_inputs, tmp_path, monkeypatch):
    monkeypatch.setitem(S38.TAG_SEEDS, "mg_ts", [0, 1])
    out = tmp_path / "out"
    args = ["--tag", "mg_ts", "--results-dir", str(e2e_inputs), "--out-dir", str(out), "--workers", "1", "--min-free-gb", "0"]
    r = S38.main(args + ["--checks-only"])
    reg = r["regression"]
    assert reg["n_seeds"] == 2 and not out.exists()
    assert reg["4_subsamples"]["n_subsamples"] == 2 * 2 * S38.N_REDRAWS                  # n = 390, 500 below n_cal = 1000
    assert reg["5_M64_equal_across_R"]["n_comparisons"] == 2 * (2 * S38.N_REDRAWS + 1) * 4
    S38.main(args)
    blob = json.loads((out / "cc_s38_calibration_budget_mg_ts.json").read_text(encoding="utf-8"))
    assert (out / "log_s38_mg_ts.txt").exists()
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    row = blob["per_seed"][0]
    assert sorted(row["cells"]) == sorted(f"n={n}|R={R}" for n in ("390", "500", "full") for R in S38.R_LIST)
    assert len(row["cells"]["n=full|R=64"]) == 1 and row["cells"]["n=full|R=64"][0]["r"] is None
    assert len(row["cells"]["n=390|R=256"]) == S38.N_REDRAWS
    cells = blob["summary"]["cells"]
    assert cells["n=1500|R=64|B=64"]["empty"] and cells["n=3000|R=1024|B=256"]["empty"]
    same = cells["n=1000|R=64|B=64"]
    assert same["same_as_full"] and same["test_cov"] == cells["n=full|R=64|B=64"]["test_cov"]
    assert cells["n=390|R=256|B=256"]["total_calibration_shots"] == 99840
    for x in row["cells"]["n=390|R=128"]:
        for B, dep in x["fs"]["by_budget"].items():
            assert int(B) <= 128 and (dep is None or dep["policy"] in ("M64", "M128", "L2s"))
    assert set(blob["summary"]["r38_2"]) == {"0.9", "0.95", "0.975"}
    assert "check_b256" in blob["summary"]["shared_vs_stored_fs_d54"]
    with pytest.raises(SystemExit):
        S38.main(args)


def test_tampered_stored_s8_aborts(e2e_inputs, tmp_path, monkeypatch):
    monkeypatch.setitem(S38.TAG_SEEDS, "mg_ts", [0, 1])
    root = tmp_path / "in"
    (root / "instances").mkdir(parents=True)
    for f in e2e_inputs.iterdir():
        if f.is_file():
            (root / f.name).write_bytes(f.read_bytes())
    for f in (e2e_inputs / "instances").iterdir():
        (root / "instances" / f.name).write_bytes(f.read_bytes())
    blob = json.loads((root / "cc_s8_fs_levels_mg_ts.json").read_text(encoding="utf-8"))
    blob["per_seed"][0]["procedures"]["fs_d54"]["chain_prefix_len"]["M64|dshot=0.01"] += 1
    (root / "cc_s8_fs_levels_mg_ts.json").write_text(json.dumps(blob), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        S38.main(["--tag", "mg_ts", "--results-dir", str(root), "--out-dir", str(out), "--workers", "1", "--min-free-gb", "0",
                  "--checks-only"])
    assert not out.exists()


def test_refusals(tmp_path, monkeypatch):
    (tmp_path / "cc_s38_calibration_budget_sb_ts.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        S38.main(["--tag", "sb_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    monkeypatch.setattr(S36, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED"):
        S38.main(["--tag", "sb_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path / "o"), "--checks-only"])
