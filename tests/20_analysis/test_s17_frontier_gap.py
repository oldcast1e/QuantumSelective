# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s17_frontier_gap.py (S17, plan v13 sections 2.1 to 2.5).

  * D on hand examples (fractional knapsack; Pr(K >= 1/b)); D is zero for equal gaps when b K >= 1 and K = 0 inputs
  * C_match and C_grid are zero when the ladder and the fixed read coincide (inputs with p in {0, 1})
  * grid M selection (largest grid M <= shots, None below 64)
  * Spearman helper against scipy (ties, constants, n < 3); relabel drop rule (fewer than five certified seeds)
  * synthetic end to end (inline, one worker): stored e2r and S7 inputs are produced by the project's own
    functions, the three regression checks pass, the cell values equal a direct recomputation, g is the stored g,
    output once and refusal to overwrite, --checks-only writes nothing
  * tampered stored inputs abort without output: share, mean margin, ladder replay, S7 fixed-read coverage,
    frozen-file hash
  * importing the script changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_e2_heterogeneity as E2  # noqa: E402
import cc_e2r_perseed as E2R  # noqa: E402
import cc_ladder_dp as DP  # noqa: E402
import cc_s7_cost_diagnostics as S7  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402

SEEDS_T = [0, 1]
H_T = [0.0, 0.5, 1.0]
TAG = "sb_ts"


# ----------------------------------------------------------------------------------- definitions on hand examples
def test_d_index_hand_example():
    K = np.array([0.0, 0.1, 0.2, 0.4])
    # costs of taking an item fully are 1/(4K): 0.625 (K=.4), 1.25 (K=.2), 2.5 (K=.1)
    phi, tail, D = S17.d_index(K, 1.0)          # 1 full item + 0.375/1.25 of the second
    assert math.isclose(phi, (1 + 0.3) / 4) and tail == 0.0 and math.isclose(D, 0.325)
    phi, tail, D = S17.d_index(K, 2.0)          # 2 full items + 0.125/2.5 of the third
    assert math.isclose(phi, 2.05 / 4) and tail == 0.0 and math.isclose(D, 0.5125)
    phi, tail, D = S17.d_index(K, 3.0)          # 2 full + (3 - 1.875)/2.5 = 0.45; K >= 1/3 only for K = 0.4
    assert math.isclose(phi, 2.45 / 4) and math.isclose(tail, 0.25) and math.isclose(D, 2.45 / 4 - 0.25)
    phi, tail, D = S17.d_index(K, 10.0)         # budget covers every item with K > 0 and every K >= 0.1
    assert math.isclose(phi, 0.75) and math.isclose(tail, 0.75) and abs(D) < 1e-15


def test_d_zero_for_equal_gaps_when_budget_reaches_them_and_for_zero_gaps():
    K = np.full(50, 0.3)
    for b in (4.0, 10.0, 100.0):                # b K >= 1: every input can be taken by the per-input cap too
        phi, tail, D = S17.d_index(K, b)
        assert phi == 1.0 and tail == 1.0 and D == 0.0
    phi, tail, D = S17.d_index(K, 2.0)          # b K = 0.6 < 1: the average-budget value is b K, the cap rule has none
    assert math.isclose(phi, 0.6) and tail == 0.0 and math.isclose(D, 0.6)
    phi, tail, D = S17.d_index(np.zeros(20), 5.0)
    assert phi == 0.0 and tail == 0.0 and D == 0.0


def test_c_zero_when_ladder_and_fixed_read_coincide():
    p1 = np.array([0.0, 1.0] * 20)
    st = S17.cell_stats(p1, 0.3, 0.05, 64.0)
    assert st["B"] == 64.0 and st["M_match"] == 64 and st["M_grid"] == 64
    assert st["cov_ladder_exact"] == 1.0 and st["cov_fixed_match"] == 1.0 and st["cov_fixed_grid"] == 1.0
    assert st["C_match"] == 0.0 and st["C_grid"] == 0.0
    assert st["phi_diff"] <= 1e-12


def test_largest_grid_m():
    assert S17.largest_grid_M(63.9) is None
    assert S17.largest_grid_M(64) == 64
    assert S17.largest_grid_M(255.999) == 128
    assert S17.largest_grid_M(256) == 256
    assert S17.largest_grid_M(5000) == 1024


def test_cell_stats_wiring_on_synthetic_probabilities():
    rng = np.random.default_rng(5)
    q = rng.beta(0.4, 0.4, 300).clip(1e-6, 1 - 1e-6)
    lam, dsh, shots = 0.5, 0.05, 140.0
    st = S17.cell_stats(q, lam, dsh, shots)
    rec = S7.analyse_seed(q, lam, dsh)
    K, _ = S7.info_gap(q, lam)
    B = rec["d_shots"]["B_expected_shots"]
    b = B / math.log(1 / dsh)
    assert st["B"] == B and math.isclose(st["b"], b)
    assert math.isclose(st["D"], S7.knapsack_phi(K, b) - float(np.mean(K >= 1 / b)), abs_tol=1e-15)
    assert st["M_match"] == int(math.floor(B))
    assert math.isclose(st["cov_fixed_match"], float(DP.fixed_accept_prob(q, int(math.floor(B)), lam, dsh).mean()))
    assert st["M_grid"] == 128
    assert math.isclose(st["C_grid"], rec["b_U"]["ladder_E"]["cov_exact"] - rec["b_U"]["fixed_M128"]["cov_exact"])
    # the stored test shots below 64 leave an empty comparator: coverage 0
    st0 = S17.cell_stats(q, lam, dsh, 60.0)
    assert st0["M_grid"] is None and st0["B_over_M_grid"] is None
    assert math.isclose(st0["C_grid"], rec["b_U"]["ladder_E"]["cov_exact"])
    # the memo returns the same numbers
    memo = {}
    a1 = S17.cell_stats(q, lam, dsh, shots, memo)
    a2 = S17.cell_stats(q, lam, dsh, shots, memo)
    assert a1 == a2 == st


# ----------------------------------------------------------------------------------- statistics helpers
def test_spearman_against_scipy():
    rng = np.random.default_rng(1)
    for _ in range(20):
        x, y = rng.normal(size=7), rng.normal(size=7)
        assert math.isclose(S17.spearman(x, y), float(spearmanr(x, y)[0]), abs_tol=1e-12)
    x = [1, 2, 2, 3, 4, 4, 4]
    y = [3, 1, 2, 2, 5, 5, 6]
    assert math.isclose(S17.spearman(x, y), float(spearmanr(x, y)[0]), abs_tol=1e-12)
    assert S17.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert S17.spearman([1, 1, 1], [1, 2, 3]) is None
    assert S17.spearman([1, 2], [2, 1]) is None


def _row(seed, certified, g, D=0.1, Cm=0.02, Cg=0.03, B=200.0, shots=210.0):
    r = {"seed": seed, "certified": certified, "g": g}
    if certified:
        m_grid, m_grid_B = S17.largest_grid_M(shots), S17.largest_grid_M(B)
        r.update({"D": D, "C_match": Cm, "C_grid": Cg, "B": B, "test_shots_stored": shots, "M_grid": m_grid,
                  "grid_M_differs": m_grid != m_grid_B,
                  "B_over_M_grid": B / m_grid if m_grid else None})
    return r


def test_h_cell_primary_and_secondary_g():
    rows = [_row(s, True, 0.1 * s, D=0.1 * s, B=100.0 + s, shots=120.0 + s) for s in range(4)]
    rows += [_row(4, False, -0.4), _row(5, False, -0.2)]
    c = S17.h_cell(0.5, rows)
    assert c["n_certified"] == 4 and c["uncertified_seeds"] == [4, 5]
    assert math.isclose(c["D"]["mean"], np.mean([0, 0.1, 0.2, 0.3]))
    assert math.isclose(c["g_primary_mean_all_seeds"], np.mean([0, 0.1, 0.2, 0.3, -0.4, -0.2]))
    assert math.isclose(c["g_secondary_mean_certified_seeds"], 0.15) and c["g_primary_n"] == 6
    assert c["n_seeds_grid_M_differs_B_vs_test_shots"] == 0 and c["grid_M_counts_by_test_shots"]["64"] == 4
    # B = 100 -> grid 64, stored shots 130 -> grid 128: a different M
    rows2 = [_row(0, True, 0.0, B=100.0, shots=130.0), _row(1, True, 0.0, B=150.0, shots=160.0)]
    assert S17.h_cell(0.5, rows2)["n_seeds_grid_M_differs_B_vs_test_shots"] == 1


def _cells(n_cert_by_h):
    out = []
    for i, (h, n) in enumerate(n_cert_by_h):
        rows = [_row(s, True, 0.01 * i, D=0.05 * i, Cm=0.01 * i, Cg=0.02 * i) for s in range(n)]
        rows += [_row(n + j, False, -0.1) for j in range(20 - n)]
        out.append(S17.h_cell(h, rows))
    return out


def test_relabel_drops_h_with_fewer_than_five_certified_seeds():
    cells = _cells([(0.0, 20), (0.15, 3), (0.3, 5), (0.5, 4), (0.7, 12), (0.85, 20), (1.0, 7)])
    r = S17.rank_correlations(cells, 5)
    assert r["h_dropped_fewer_than_5_certified"] == [0.15, 0.5] and r["h_used"] == [0.0, 0.3, 0.7, 0.85, 1.0]
    assert r["n_h"] == 5
    assert r["rho_D_C_match"] == pytest.approx(1.0)
    assert r["secondary_g"]["rho_D_g"] == pytest.approx(1.0)          # g over certified seeds is 0.01 i
    used = [c for c in cells if c["n_certified"] >= 5]
    assert r["primary_g"]["rho_D_g"] == pytest.approx(float(spearmanr(
        [c["D"]["mean"] for c in used], [c["g_primary_mean_all_seeds"] for c in used])[0]))
    # variant orig: nothing is dropped, an h without a certified seed stops the run
    with pytest.raises(SystemExit, match="STOP"):
        S17.rank_correlations(_cells([(0.0, 20), (0.5, 0), (1.0, 20)]), None)
    assert S17.rank_correlations(cells, None)["h_dropped_fewer_than_5_certified"] == []


# ----------------------------------------------------------------------------------- frozen files
def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s17_frontier_gap" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    after = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert after == before
    assert all(v["match"] for v in S17.frozen_state().values())


# ----------------------------------------------------------------------------------- synthetic end to end
def _dump(path: Path, s: int, n=(250, 500, 400)):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        q = rng.beta(0.3, 0.3, m).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """Stored inputs made by the project's own e2r functions on small synthetic dumps (tag sb_ts)."""
    rd = tmp_path_factory.mktemp("res")
    inst = rd / "instances"
    inst.mkdir()
    files = []
    for s in SEEDS_T:
        _dump(inst / f"cc_{TAG}_seed{s}.npz", s)
        files.append(str(inst / f"cc_{TAG}_seed{s}.npz"))
    per_seed, per_h, mix = {v: {} for v in S17.VARIANTS}, {v: {} for v in S17.VARIANTS}, []
    for h in H_T:
        rows, margins, mc, _lc = E2R.process_h(files, h, list(S17.VARIANTS), 0.3, 2.5, 0.8, lambda m: None)
        mix += mc
        for v in S17.VARIANTS:
            per_seed[v][str(h)] = rows[v]
            per_h[v][str(h)] = E2R.summarize_cell(rows[v], margins)
    cfg = {"tag": TAG, "variants": list(S17.VARIANTS), "t_easy": 0.3, "t_hard": 2.5, "h": H_T, "alpha_scale": 0.8,
           "fixed_Ms": E2.FIXED_MS, "seeds": SEEDS_T, "n_seeds": len(SEEDS_T)}
    (rd / f"cc_e2r_perseed_{TAG}.json").write_text(json.dumps(
        {"config": cfg, "per_h": per_h, "per_seed": per_seed, "mixture_checks": mix}), encoding="utf-8")
    s7_rows = []
    for s in SEEDS_T:
        d = np.load(files[s])
        lam, dsh = 0.55, 0.05
        rec = S7.analyse_seed(np.asarray(d["p_exact_test"])[:, 1], lam, dsh)
        rec.update({"seed": s, "a2_ladder_test_cov_one_draw": 0.6, "a2_ladder_test_shots_one_draw": 150.0 + 90 * s})
        s7_rows.append(rec)
    (rd / f"cc_s7_cost_diagnostics_{TAG}.json").write_text(json.dumps(
        {"config": {"skipped_seeds_ladder_not_certified": []}, "per_seed": s7_rows}), encoding="utf-8")
    return rd


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setattr(S17, "SEEDS", SEEDS_T)
    monkeypatch.setattr(S17, "H_GRID", H_T)
    monkeypatch.setattr(S17, "MIN_CERT_RELABEL", 1)


def _copy(stored, tmp_path):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    return rd


def _run(rd, od, *extra):
    return S17.main(["--tag", TAG, "--results-dir", str(rd), "--out-dir", str(od), "--workers", "1", *extra])


def test_end_to_end_values_and_refusal(stored, tmp_path):
    od = tmp_path / "out"
    assert _run(stored, od, "--checks-only") is None
    assert not od.exists() or not list(od.iterdir())
    out = _run(stored, od)
    p = od / f"cc_s17_frontier_gap_{TAG}.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) >= {"config", "provenance", "regression", "reading_rule_input", "rank_correlations", "per_h",
                         "real_task", "per_seed"}
    reg = blob["regression"]
    for k in ("a_share_equals_stored_mixture_checks", "b_mean_margin_equals_stored_old_aggregate",
              "c_ladder_replay_equals_stored_test_cov_and_test_shots", "g_mean_equals_stored_per_h_mean_g",
              "phi_b_equals_S7_asymptotic_baseline", "real_task_fixed_read_replay_equals_stored_S7_cov_exact"):
        assert reg[k]["pass"] is True
    assert reg["a_share_equals_stored_mixture_checks"]["n_compared"] == len(SEEDS_T) * len(H_T) * 3
    assert reg["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert len(blob["provenance"]["dumps_sha256"]) == len(SEEDS_T)
    assert blob["provenance"]["modules"]["sha256"]["cc_s7_cost_diagnostics.py"] == _sha(SCRIPTS / "cc_s7_cost_diagnostics.py")
    st = json.loads((stored / f"cc_e2r_perseed_{TAG}.json").read_text(encoding="utf-8"))
    n_cert = 0
    for v in S17.VARIANTS:
        for h in H_T:
            for r_out, r_st in zip(blob["per_seed"][v][str(h)], st["per_seed"][v][str(h)]):
                assert r_out["g"] == r_st["g"] and r_out["certified"] == r_st["ladder"]["certified"]
                if not r_out["certified"]:
                    assert "D" not in r_out
                    continue
                n_cert += 1
                d = np.load(stored / "instances" / f"cc_{TAG}_seed{r_out['seed']}.npz")
                rmix = np.random.default_rng(50000 + r_out["seed"])
                for name in ("dev", "cal", "test"):
                    pm, _ = E2R.mix_checked(d[f"p_exact_{name}"], h, rmix, 0.3, 2.5)
                ref = S17.cell_stats(pm[:, 1], r_st["ladder"]["lambda"], r_st["ladder"]["dshot"],
                                     r_st["ladder"]["test_shots"])
                for k in ("D", "C_match", "C_grid", "B", "M_grid"):
                    assert r_out[k] == ref[k]
    assert n_cert > 0                                   # the synthetic data certify some ladders
    for v in S17.VARIANTS:
        for h in H_T:
            c = blob["per_h"][v][str(h)]
            assert math.isclose(c["g_primary_mean_all_seeds"], st["per_h"][v][str(h)]["mean_g"], abs_tol=1e-12)
            assert c["n_certified"] == st["per_h"][v][str(h)]["n_ladder_certified"]
    # real task block: C_match uses floor(B) and the stored S7 fields
    s7 = json.loads((stored / f"cc_s7_cost_diagnostics_{TAG}.json").read_text(encoding="utf-8"))
    for r_out, r_s7 in zip(blob["real_task"]["per_seed"], s7["per_seed"]):
        B = r_s7["d_shots"]["B_expected_shots"]
        m = S17.largest_grid_M(r_s7["a2_ladder_test_shots_one_draw"])
        assert r_out["M_match"] == int(math.floor(B)) and r_out["M_grid"] == m
        assert math.isclose(r_out["C_grid"], r_s7["b_U"]["ladder_E"]["cov_exact"] - r_s7["b_U"][f"fixed_M{m}"]["cov_exact"])
    assert blob["real_task"]["n_seeds"] == len(SEEDS_T)
    # refusal to overwrite, byte-identical file afterwards
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od)
    assert p.read_bytes() == b1
    assert out["reading_rule_input"]["threshold"] == 0.7


@pytest.mark.parametrize("what", ["share", "margin", "replay", "gmean"])
def test_tampered_stored_input_aborts_without_output(stored, tmp_path, what):
    rd = _copy(stored, tmp_path)
    pth = rd / f"cc_e2r_perseed_{TAG}.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    if what == "share":
        st["mixture_checks"][3]["share"] += 1e-9
    elif what == "margin":
        st["per_h"]["orig"]["0.5"]["old_aggregate"]["mean_margin"] += 1e-9
    elif what == "replay":
        rows = [r for h in H_T for r in st["per_seed"]["orig"][str(h)] if r["ladder"]["certified"]]
        rows[0]["ladder"]["test_cov"] += 1e-9
    else:
        st["per_h"]["relabel"]["1.0"]["mean_g"] += 1e-9
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        _run(rd, od)
    assert not (od / f"cc_s17_frontier_gap_{TAG}.json").exists()


def test_tampered_s7_fixed_read_aborts_without_output(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    pth = rd / f"cc_s7_cost_diagnostics_{TAG}.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    for r in st["per_seed"]:
        for k in r["b_U"]:
            if k.startswith("fixed_"):
                r["b_U"][k]["cov_exact"] += 1e-9
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED real task"):
        _run(rd, od)
    assert not (od / f"cc_s17_frontier_gap_{TAG}.json").exists()


def test_frozen_hash_mismatch_refuses(stored, tmp_path, monkeypatch):
    bad = dict(S17.FROZEN_EXPECTED)
    bad["cc_risk_control.py"] = "0" * 64
    monkeypatch.setattr(S17, "FROZEN_EXPECTED", bad)
    with pytest.raises(SystemExit, match="REFUSED: a frozen file differs"):
        _run(stored, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_plan_configuration_mismatch_refuses(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    pth = rd / f"cc_e2r_perseed_{TAG}.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["config"]["t_hard"] = 2.0
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED: stored e2r configuration"):
        _run(rd, tmp_path / "out")


def test_worker_pool_gives_the_same_numbers_as_inline(stored, tmp_path):
    a = _run(stored, tmp_path / "inline")
    b = S17.main(["--tag", TAG, "--results-dir", str(stored), "--out-dir", str(tmp_path / "pool"), "--workers", "2"])
    for key in ("per_seed", "per_h", "rank_correlations", "real_task", "reading_rule_input"):
        assert a[key] == b[key]
    assert b["config"]["workers"] == 2 and a["config"]["workers"] == 1
