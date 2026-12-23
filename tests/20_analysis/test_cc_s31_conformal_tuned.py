# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s31_conformal_tuned.py (S31, plan v15 section 3 and section 4).

Synthetic dumps and stored files built by the project's own S11 / A4 functions only (no real result file is read):
  * level grid from integers (A4's six levels on it); estimate (n eps - e) / s with n the number of estimation inputs; on the
    calibration inputs the number of errors equals the empty sets plus the wrong singletons
  * selection rule: largest singleton count among e_hat <= alpha, ties -> the smaller eps, s = 0 and no candidate, Q infinite
    giving s = 0; V1 / V2 records against a brute-force recomputation
  * the test-batch estimate and the other B3 values equal A4.analyse_seed at its six levels; A4's M = 64 counts equal
    E2.fixed_sim's draw
  * the plan section 5 sentence filled from result dicts (unselected seeds counted as coverage 0 in x, y and left out of a, b)
  * end to end: checks-only writes nothing, output once, refusal to overwrite, tampered A4 / S11 values abort without output,
    worker pool equals inline, plan-hash refusal, a runner-registered third tag without an A4 reference
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_a4_baselines as A4  # noqa: E402
import cc_e2_heterogeneity as E2  # noqa: E402
import cc_s11_fine_fixed as S11  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s31_conformal_tuned as S31  # noqa: E402

SEEDS = [0, 1, 2]
N = (400, 1200, 1000)


def _dump(path: Path, s: int):
    rng = np.random.default_rng(600 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        q = np.where(rng.random(m) < 0.55, rng.beta(0.15, 0.15, m), rng.uniform(0.25, 0.75, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def _make_inputs(root: Path, tag: str, seeds):
    rd = root / f"res_{tag}"
    inst = rd / "instances"
    inst.mkdir(parents=True)
    s11, a4 = [], []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            s11.append(S11.analyse_seed(d))
            a4.append(A4.analyse_seed(d, 20))
    (rd / f"cc_s11_fine_fixed_{tag}.json").write_text(json.dumps({"per_seed": s11}, default=float), encoding="utf-8")
    (rd / f"cc_a4_baselines_{tag}.json").write_text(json.dumps({"per_seed": a4}, allow_nan=False), encoding="utf-8")
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s31"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S31.TAG_SEEDS, "sb_ts", SEEDS)
    monkeypatch.setitem(S31.TAG_SEEDS, "q12_ts", SEEDS)


def _run(rd, od, *extra, tag="sb_ts", workers="1"):
    return S31.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra])


def _counts(n, M, seed):
    rng = np.random.default_rng(seed)
    q = np.where(rng.random(n) < 0.5, rng.beta(0.2, 0.2, n), rng.uniform(0.2, 0.8, n))
    y = (rng.random(n) < q).astype(int)
    return rng.binomial(M, q).astype(float), y


# ------------------------------------------------------------------------------------- pure helpers
def test_level_grid():
    assert len(S31.K_GRID) == 400 and S31.K_GRID[0] == 1 and S31.K_GRID[-1] == 400
    assert [S31.eps_of(k) for k in S31.A4_K] == list(A4.B3_EPS)
    assert all(f"{S31.eps_of(k)}" == f"{e}" for k, e in zip(S31.A4_K, A4.B3_EPS))


def test_estimate_formula():
    assert S31.estimate(1000, 0.1, 30, 700) == pytest.approx((100 - 30) / 700)
    assert S31.estimate(1000, 0.1, 30, 0) is None
    assert S31.estimate(10, 0.05, 2, 4) < 0                       # negative estimates stay as computed


def test_errors_equal_empty_plus_wrong_singletons():
    k, y = _counts(1500, 128, 4)
    for eps in (0.01, 0.05, 0.12, 0.3, 0.4):
        r = A4.b3_conformal(k, y, k, 128, eps)
        covered = np.where(y == 1, r["in1"], r["in0"])
        n_err = int((~covered).sum())
        n_empty = int((r["size"] == 0).sum())
        n_wrong_single = int((r["accept"] & (r["pred"] != y)).sum())
        assert n_err == n_empty + n_wrong_single


def test_select_level_rules():
    ks = [1, 2, 3, 4, 5]
    singles = [0, 10, 12, 12, 11]
    est = [None, 0.05, 0.09, 0.08, 0.30]
    assert S31.select_level(ks, singles, est, 0.10) == (2, 3)     # k = 3 and 4 tie on 12 -> the smaller eps
    assert S31.select_level(ks, singles, est, 0.085) == (3, 2)    # k = 3 no longer a candidate
    assert S31.select_level(ks, singles, est, 0.01) == (None, 0)
    assert S31.select_level(ks, [0, 0, 0, 0, 0], [None] * 5, 1.0) == (None, 0)
    with pytest.raises(AssertionError):
        S31.select_level([2, 1], [1, 1], [0.0, 0.0], 1.0)


def test_infinite_quantile_gives_no_singleton():
    k = np.zeros(300)                                             # class 1 never observed
    y = np.ones(300, int)                                         # true label 1 -> every calibration score is +inf
    r = A4.b3_conformal(k, y, k, 64, 0.2)
    assert r["Q"] == float("inf") and int(r["accept"].sum()) == 0
    scan = S31.level_scan(k, y, k, y, 64, ks=[1, 200, 400])
    assert scan["s1"] == [0, 0, 0] and scan["est1"] == [None, None, None]
    v = S31.variant_record(scan, "V1", 0.5)
    assert v["selected"] is False and v["test_cov"] == 0.0 and v["test_risk"] is None and not v["risk_above_alpha"]


def test_variant_records_against_brute_force():
    kc, yc = _counts(1200, 256, 7)
    kt, yt = _counts(900, 256, 8)
    ks = list(range(1, 401, 7))
    scan = S31.level_scan(kc, yc, kt, yt, 256, ks=ks)
    for V, alpha in (("V1", 0.06), ("V2", 0.06), ("V1", 0.15), ("V2", 0.001)):
        best = None
        for k in ks:
            eps = k / 1000
            src = kc if V == "V1" else kt
            r = A4.b3_conformal(kc, yc, src, 256, eps)
            n = len(src)
            s, e = int(r["accept"].sum()), int((r["size"] == 0).sum())
            if s and (n * eps - e) / s <= alpha and (best is None or s > best[1]):
                best = (k, s)
        rec = S31.variant_record(scan, V, alpha)
        if best is None:
            assert rec["selected"] is False
            continue
        assert rec["selected_k"] == best[0]
        r = A4.b3_conformal(kc, yc, kt, 256, best[0] / 1000)
        acc = r["accept"]
        assert rec["test_cov"] == acc.mean()
        assert rec["test_risk"] == ((r["pred"][acc] != yt[acc]).mean() if acc.any() else None)


def test_a4_record_m64_equals_fixed_sim():
    p = np.stack([1 - np.linspace(0.01, 0.99, 500), np.linspace(0.01, 0.99, 500)], 1)
    st = A4.make_stream(p, A4.SEED_CAL, 3)
    k = E2.fixed_sim(p, 64, np.random.default_rng(A4.SEED_CAL + 3))
    assert np.array_equal(st.at(64), k)
    k128 = E2.fixed_sim(p, 128, np.random.default_rng(A4.SEED_CAL + 3))
    assert not np.array_equal(st.at(128), k128)


def _fake(cov, above, answered, none, held_false, n=20):
    return {"summary": {"256": {"V1": {"mean_test_cov_all_seeds_unselected_as_0": cov, "n_risk_above_alpha_answered": above,
                                       "n_answered": answered, "n_no_selected_level": none, "n_seeds": n},
                                "pi_M": {"n_test_risk_held_false": held_false}}}}


def test_sentence_values():
    v = S31.sentence_values({"q12_ts": _fake(0.91234, 9, 20, 0, 1), "sb_ts": _fake(0.88, 7, 19, 1, 0)})
    assert ("answers 0.912 and 0.880 of the inputs at $M{=}256$, and its test risk is above the target in 9 and 7 of $20$ "
            "seeds (1 and 0 for the fixed budget") in v["sentence"]
    assert "\\cite{szabadvary2025reject}" in v["sentence"]
    assert v["seeds_without_selected_level"] == {"q12_ts": 0, "sb_ts": 1} and v["twenty_seeds_each"]
    with pytest.raises(ValueError):
        S31.sentence_values({"sb_ts": _fake(0.9, 1, 20, 0, 0)})


def test_summary_denominators():
    def rec(sel, cov, risk, above):
        return {"selected": sel, "answered": risk is not None, "test_cov": cov, "test_risk": risk, "risk_above_alpha": above,
                "selected_eps": 0.1 if sel else None}
    rows = []
    for i, (sel, cov, risk, above) in enumerate([(True, 0.9, 0.12, True), (False, 0.0, None, False), (True, 0.8, 0.05, False)]):
        by = {}
        for M in S31.MS:
            x = rec(sel, cov, risk, above)
            by[str(M)] = {"V1": x, "V2": x, "V1_minus_pi_M_test_cov": cov - 0.85, "V2_minus_pi_M_test_cov": cov - 0.85,
                          "pi_M": {"certified": True, "test_cov": 0.85, "test_risk": 0.1, "test_risk_held": i != 0}}
        rows.append({"by_M": by})
    s = S31.summarise(rows)["256"]
    assert s["V1"]["mean_test_cov_all_seeds_unselected_as_0"] == pytest.approx((0.9 + 0.0 + 0.8) / 3)
    assert s["V1"]["n_answered"] == 2 and s["V1"]["n_risk_above_alpha_answered"] == 1 and s["V1"]["n_no_selected_level"] == 1
    assert s["V1"]["mean_test_risk_answered"] == pytest.approx((0.12 + 0.05) / 2)
    assert s["pi_M"]["n_test_risk_held_false"] == 1 and s["pi_M"]["n_certified"] == 3


# ------------------------------------------------------------------------------------- end to end
def test_end_to_end(stored, tmp_path):
    od = tmp_path / "out"
    r = _run(stored, od, "--checks-only")
    assert r["regression"]["a4_six_levels_five_M_equal_stored_A4"]["n_cells"] == len(SEEDS) * 30
    assert not od.exists() or not any(od.iterdir())
    out = _run(stored, od)
    p = od / "cc_s31_conformal_tuned_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert blob["provenance"]["plan_sha256"] == S31.PLAN_SHA256 and blob["config"]["source"]["version"].startswith("arXiv")
    with pytest.raises(SystemExit):
        _run(stored, od)
    # independent recomputation of V1 at M = 256 for seed 2
    st11 = {r["seed"]: r for r in json.loads((stored / "cc_s11_fine_fixed_sb_ts.json").read_text())["per_seed"]}
    with np.load(stored / "instances" / "cc_sb_ts_seed2.npz") as d:
        alpha = A1.alpha_from_dev(d)
        kc = A4.make_stream(d["p_exact_cal"], 1000, 2).at(256)
        kt = A4.test_stream(np.asarray(d["p_exact_test"], float), 2).at(256)
        yc, yt = d["y_cal"].astype(int), d["y_test"].astype(int)
    best = None
    for k in range(1, 401):
        r1 = A4.b3_conformal(kc, yc, kc, 256, k / 1000)
        s, e = int(r1["accept"].sum()), int((r1["size"] == 0).sum())
        if s and (len(yc) * (k / 1000) - e) / s <= alpha and (best is None or s > best[1]):
            best = (k, s)
    rec = {r["seed"]: r for r in blob["per_seed"]}[2]["by_M"]["256"]
    if best is None:
        assert rec["V1"]["selected"] is False
    else:
        assert rec["V1"]["selected_k"] == best[0]
    pi = st11[2]["fixed9"]["256"]
    assert rec["V1_minus_pi_M_test_cov"] == pytest.approx(rec["V1"]["test_cov"] - (pi["test_cov"] if pi["certified"] else 0.0))
    s = out["summary"]["256"]
    assert s["pi_M"]["n_test_risk_held_false"] == sum(1 for r in st11.values() if r["fixed9"]["256"]["certified"]
                                                      and not r["fixed9"]["256"]["test_risk_held"])
    _run(stored, od, "--label", "rerun")
    assert (od / "cc_s31_conformal_tuned_sb_ts_rerun.json").exists()


@pytest.mark.parametrize("what", ["a4_cov", "a4_sigma", "s11_m64"])
def test_tampered_stored_inputs_abort_without_output(stored, tmp_path, what):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    if what.startswith("a4"):
        f = rd / "cc_a4_baselines_sb_ts.json"
        b = json.loads(f.read_text())
        m = b["per_seed"][1]["methods"]["B3-conformal (M=512, eps=0.2)"]
        if what == "a4_cov":
            m["coverage"] += 1e-9
        else:
            m["sigma_hat_marginal"] = (m["sigma_hat_marginal"] or 0.0) + 1e-9
    else:
        f = rd / "cc_s11_fine_fixed_sb_ts.json"
        b = json.loads(f.read_text())
        x = b["per_seed"][0]["fixed9"]["64"]
        if x["certified"]:
            x["cal_accepted"] += 1
        else:
            x.update({"certified": True, "lambda": 0.02, "dshot": 0.1, "cal_accepted": 1, "test_cov": 0.5, "test_risk": 0.1,
                      "test_risk_held": True})
    f.write_text(json.dumps(b), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit):
        _run(rd, od)
    assert not (od / "cc_s31_conformal_tuned_sb_ts.json").exists()


def test_worker_pool_equals_inline(stored, tmp_path):
    a = _run(stored, tmp_path / "a", workers="1")
    b = _run(stored, tmp_path / "b", workers="2")
    assert a["summary"] == b["summary"] and a["per_seed"] == b["per_seed"]


def test_plan_hash_refusal(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(S31, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        _run(stored, tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_runner_registered_third_tag_without_a4(stored, tmp_path, monkeypatch):
    import run_s29_s31 as RUN
    rd = tmp_path / "res3"
    (rd / "instances").mkdir(parents=True)
    for s in SEEDS:
        shutil.copy(stored / "instances" / f"cc_sb_ts_seed{s}.npz", rd / "instances" / f"cc_mg_ts_seed{s}.npz")
    shutil.copy(stored / "cc_s11_fine_fixed_sb_ts.json", rd / "cc_s11_fine_fixed_mg_ts.json")
    monkeypatch.setattr(RUN, "THIRD_SEEDS", SEEDS)
    monkeypatch.delitem(S31.TAG_SEEDS, "mg_ts", raising=False)
    RUN.register(S31)
    chk = _run(rd, tmp_path / "o3", "--checks-only", tag="mg_ts")
    assert chk["regression"]["a4_six_levels_five_M_equal_stored_A4"]["status"].startswith("no A4 regression reference")
    out = _run(rd, tmp_path / "o3", tag="mg_ts")
    ref = _run(stored, tmp_path / "o4")
    assert out["summary"] == ref["summary"]
    monkeypatch.delitem(S31.TAG_SEEDS, "mg_ts", raising=False)


def test_import_changes_no_frozen_file():
    assert all(v["match"] for v in S17.frozen_state().values())
    assert S31.PLAN_SHA256 == "e7df56e7a9242bbbd05deffc5569f7db2efdfa3bb765d5dcf399729e401cc4b3"
