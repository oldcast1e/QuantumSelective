# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s33_procedures.py (S33, plan v16 section 2 and section 4).

Synthetic dumps and a stored S8 file built by the project's own S8 function only (no real result file is read).
  * Holm: a hand-computed example (with ties), the thresholds (first = delta/360 and delta/1080 exactly), Holm contains
    Bonferroni at the same level
  * graphical procedure (plan section 2 (b)): the zero-denominator rule on a two-node graph, the complete graph with equal
    weights reproduces Holm (hand-checkable special case), rejected rows / columns / diagonal are 0, the other choice rules
    (smallest p-value, largest node number) give the same rejection set, all 360 rejected without warnings or non-finite
    values, a single remaining chain is tested at the full level, equality with chainwise fixed-sequence testing when no chain
    is rejected to its end (containment otherwise), a node at level 0 is not tested, an invalid graph is refused
  * Pareto Testing: the Pareto set with dominance and ties (and the eq. (5) strict set), the tie rule of the order, the prefix
    rule and a zero-acceptance stop on D_testing, the reproducibility of the split
  * per-seed analysis on synthetic seeds, and end to end: checks-only writes nothing, output once with allow_nan=False, refusal
    to overwrite, a tampered stored S8 aborts without output, plan-hash refusal, worker pool equals inline, a runner-registered
    third tag with its run log
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s33_procedures as S33  # noqa: E402

SEEDS = [0, 1, 2]
N = (400, 1500, 1200)
DELTA = A1.DELTA_FWER


# ------------------------------------------------------------------------------------- fixtures
def _dump(path: Path, s: int):
    rng = np.random.default_rng(800 + s)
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
    rows = []
    for s in seeds:
        f = inst / f"cc_{tag}_seed{s}.npz"
        _dump(f, s)
        with np.load(f) as d:
            rows.append(S8.analyse_seed(d, procs=("fs_d18", "bonf_d360", "fs_d54", "bonf_d1080")))
    (rd / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": rows}, default=float), encoding="utf-8")
    return rd


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return _make_inputs(tmp_path_factory.mktemp("s33"), "sb_ts", SEEDS)


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setitem(S33.TAG_SEEDS, "sb_ts", SEEDS)


def _run(rd, od, *extra, tag="sb_ts", workers="1"):
    return S33.main(["--tag", tag, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers,
                     "--min-free-gb", "0", *extra])


def _graph_run(p, level, choose="lowest"):
    G, first, _last = S33.sgt_graph()
    return S33.sgt_reject(np.asarray(p, dtype=float).reshape(-1), S33.sgt_initial_levels(level, first), G, choose)


def _structured_p(rng, n_full: int, partial: bool = True) -> np.ndarray:
    """p [18, 20]: n_full chains with tiny p-values everywhere (rejected to the end), the others with a random prefix of small
    p-values (lambda index 19 downwards) followed by values between the chain level and the full level."""
    p = np.ones((18, 20))
    chains = rng.permutation(18)
    for c in chains[:n_full]:
        p[c] = rng.uniform(0, DELTA / 54 / 10, 20)
    for c in chains[n_full:]:
        cut = int(rng.integers(0, 20)) if partial else 0
        p[c] = rng.uniform(DELTA / 18 * 1.01, DELTA * 0.9, 20)
        p[c, 20 - cut:] = rng.uniform(0, DELTA / 54 / 10, cut)
    return p


# ------------------------------------------------------------------------------------- (a) Holm
def test_holm_hand_example():
    t = [0.05 / (5 - i + 1) for i in range(1, 6)]          # 0.01, 0.0125, 0.01667, 0.025, 0.05
    p = [0.01, 0.04, 0.03, 0.005, 0.2]                     # sorted 0.005 ok, 0.01 ok, 0.03 > 0.01667 stop
    assert S33.holm_reject(p, t).tolist() == [True, False, False, True, False]
    p2 = [0.012, 0.012, 0.2, 0.0001, 0.03]                 # sorted 0.0001 ok, 0.012 <= 0.0125 ok, 0.012 <= 0.01667 ok,
    assert S33.holm_reject(p2, t).tolist() == [True, True, False, True, False]   # 0.03 > 0.025 stop
    assert S33.holm_reject([0.02, 0.0, 0.05, 0.03, 0.04], t).tolist() == [False, True, False, False, False]
    assert S33.holm_reject([0.0] * 5, t).all() and not S33.holm_reject([0.011, 0.0, 0.0, 0.0, 0.0], [0.01] * 5).all()


def test_holm_thresholds_and_bonferroni():
    td, t3 = S33.holm_thresholds(360, "d"), S33.holm_thresholds(360, "d3")
    assert td[0] == A1.LEVEL_BONF == DELTA / 360 and t3[0] == DELTA / 1080 and td[-1] == DELTA
    assert t3[-1] == DELTA / 3 and all(t3[i] == DELTA / (3 * (360 - (i + 1) + 1)) for i in range(360))
    assert (np.diff(td) > 0).all() and (np.diff(t3) > 0).all()
    rng = np.random.default_rng(3)
    for _ in range(50):
        p = rng.uniform(0, 0.002, 360) ** rng.uniform(0.5, 2)
        for lv, b in (("d", DELTA / 360), ("d3", DELTA / 1080)):
            h = S33.holm_reject(p, S33.holm_thresholds(360, lv))
            assert not ((p <= b) & ~h).any()


# ------------------------------------------------------------------------------------- (b) graphical procedure
def test_zero_denominator_rule_two_nodes():
    g = np.array([[0.0, 1.0], [1.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            r = S33.sgt_reject([0.01, 0.04], [0.05, 0.0], g)
    assert r["rejected"].tolist() == [True, True] and r["n_zero_denominator_rows"] == 1 and r["n_steps"] == 2
    assert np.isfinite(r["levels"]).all() and (r["graph"] == 0).all()
    # without the passed level node 1 is not tested: p = 0.04 > 0 and its initial level is 0
    r2 = S33.sgt_reject([0.06, 0.04], [0.05, 0.0], g)
    assert r2["rejected"].tolist() == [False, False] and r2["levels"].tolist() == [0.05, 0.0]


def test_complete_graph_reproduces_holm():
    rng = np.random.default_rng(11)
    n = 5
    g = np.full((n, n), 1.0 / (n - 1))
    np.fill_diagonal(g, 0.0)
    t = [0.05 / (n - i + 1) for i in range(1, n + 1)]
    for _ in range(300):
        p = rng.uniform(0, 0.06, n) ** rng.uniform(0.5, 3)
        r = S33.sgt_reject(p, np.full(n, 0.05 / n), g)
        assert r["rejected"].tolist() == S33.holm_reject(p, t).tolist()
        assert r["max_level_sum_over_initial"] <= 1 + 1e-12


def test_three_node_hand_example():
    # A -> B (1/2), A -> C (1/2); B -> A (1); C -> B (1). Levels (0.04, 0.01, 0). p = (0.03, 0.02, 0.015).
    # step 1: A (0.03 <= 0.04) rejected: B 0.01 + 0.02 = 0.03, C 0 + 0.02 = 0.02;
    #         g_BC = (0 + 1 x 1/2)/(1 - 1 x 1/2) = 1, g_CB = (1 + 0)/(1 - 0) = 1
    # step 2: B (0.02 <= 0.03) rejected (smallest node number): C 0.02 + 0.03 x 1 = 0.05; C has a zero denominator
    # step 3: C (0.015 <= 0.05) rejected
    g = np.array([[0, 0.5, 0.5], [1.0, 0, 0], [0, 1.0, 0]])
    r = S33.sgt_reject([0.03, 0.02, 0.015], [0.04, 0.01, 0.0], g)
    assert r["rejected"].tolist() == [True, True, True] and r["n_steps"] == 3 and r["n_zero_denominator_rows"] == 1
    r1 = S33.sgt_reject([0.03, 0.035, 0.03], [0.04, 0.01, 0.0], g)
    assert r1["rejected"].tolist() == [True, False, False]
    assert r1["levels"].tolist() == pytest.approx([0.0, 0.03, 0.02], abs=1e-15)
    assert r1["graph"][1].tolist() == [0.0, 0.0, 1.0] and r1["graph"][2].tolist() == [0.0, 1.0, 0.0]


def test_rejected_rows_columns_diagonal_zero_and_invariants():
    rng = np.random.default_rng(4)
    for nf in (0, 1, 5, 17):
        p = _structured_p(rng, nf)
        r = _graph_run(p, DELTA / 18)
        g, rej = r["graph"], r["rejected"]
        assert (g[rej] == 0).all() and (g[:, rej] == 0).all() and (np.diag(g) == 0).all()
        assert (g.sum(1) <= 1 + 1e-12).all() and (g >= 0).all()
        assert r["levels"][rej].sum() == 0 and r["levels"].sum() <= (DELTA / 18) * 18 * (1 + 1e-12)
    G, first, last = S33.sgt_graph()
    assert first == [c * 20 + 19 for c in range(18)] and last == [c * 20 for c in range(18)]
    assert np.allclose(G.sum(1), 1.0, rtol=0, atol=1e-15) and (np.diag(G) == 0).all()
    assert G[last[0], first[1]] == 1.0 / 17 and G[19, 18] == 1.0 and G[0, 19] == 0.0 and (G > 0).sum() == 18 * 19 + 18 * 17


def test_other_choice_rules_give_the_same_set():
    rng = np.random.default_rng(7)
    for nf in (0, 1, 2, 6, 17):
        for level in (DELTA / 18, DELTA / 54):
            p = _structured_p(rng, nf)
            sets = [_graph_run(p, level, rule)["rejected"] for rule in ("lowest", "smallest_p", "highest")]
            assert np.array_equal(sets[0], sets[1]) and np.array_equal(sets[0], sets[2])


def test_all_360_rejected_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            for level in (DELTA / 18, DELTA / 54):
                r = _graph_run(np.zeros((18, 20)), level)
                assert r["rejected"].all() and r["n_steps"] == 360
                assert np.isfinite(r["levels"]).all() and np.isfinite(r["graph"]).all() and (r["graph"] == 0).all()
                assert S33.full_chains(r["rejected"]) == 18 and r["max_outgoing_weight"] <= 1 + 1e-12
                for rule in ("smallest_p", "highest"):
                    assert _graph_run(np.zeros((18, 20)), level, rule)["rejected"].all()


def test_single_remaining_chain_at_full_level():
    for level in (DELTA / 18, DELTA / 54):
        full = level * 18
        p = np.zeros((18, 20))
        p[17] = 1.0
        r = _graph_run(p, level)
        mask = r["rejected"].reshape(18, 20)
        assert mask[:17].all() and not mask[17].any()
        assert r["levels"][17 * 20 + 19] == pytest.approx(full, rel=1e-12)
        assert r["levels"].sum() == pytest.approx(full, rel=1e-12)
        p[17, 19] = 0.99 * full                              # above the chain level, below the full level
        r2 = _graph_run(p, level)
        m2 = r2["rejected"].reshape(18, 20)
        assert m2[17, 19] and not m2[17, :19].any()
        assert not A1.fixed_sequence_reject(p, A1.primary_order(A1.LAMBDA_GRID), level)[17, 19]


def test_equals_fixed_sequence_without_full_chain():
    rng = np.random.default_rng(9)
    o = A1.primary_order(A1.LAMBDA_GRID)
    n_differ = 0
    for nf in (0, 0, 0, 1, 3, 10, 17):
        for level in (DELTA / 18, DELTA / 54):
            p = _structured_p(rng, nf)
            fs = A1.fixed_sequence_reject(p, o, level)
            sg = _graph_run(p, level)["rejected"].reshape(18, 20)
            assert not (fs & ~sg).any()
            if S33.full_chains(fs) == 0:
                assert np.array_equal(fs, sg)
            n_differ += int(not np.array_equal(fs, sg))
    assert n_differ > 0


def test_zero_level_node_not_tested_and_invalid_graph():
    # chain 0 stops at its first node (p = 1); its later nodes have p = 0 but level 0 and are not rejected
    p = np.ones((18, 20))
    p[0, :19] = 0.0
    r = _graph_run(p, DELTA / 18)
    assert not r["rejected"].any() and r["n_zero_level_nodes_p0_not_tested"] == 19
    with pytest.raises(ValueError):
        S33.sgt_reject([0.1, 0.1], [0.05, 0.0], np.array([[0, 1.1], [1.0, 0]]))
    with pytest.raises(ValueError):
        S33.sgt_reject([0.1, 0.1], [0.05, 0.0], np.array([[0.5, 0.5], [1.0, 0]]))


# ------------------------------------------------------------------------------------- (c), (d) Pareto Testing
def test_pareto_front_dominance_and_ties():
    obj = np.array([[0.1, 0.2, 64], [0.1, 0.2, 64], [0.2, 0.2, 64], [0.05, 0.5, 128], [0.05, 0.5, 256], [0.1, 0.1, 1024],
                    [0.3, 0.6, 512]])
    assert S33.pareto_front(obj).tolist() == [True, True, False, True, False, True, False]
    # eq. (5): only strict dominance in every objective; row 6 is strictly dominated by row 0
    assert S33.pareto_front(obj, strict=True).tolist() == [True, True, True, True, True, True, False]
    assert S33.pareto_front(np.zeros((0, 3))).tolist() == []
    rng = np.random.default_rng(2)
    for _ in range(30):
        o = rng.integers(0, 4, size=(25, 3)).astype(float)
        f, fs = S33.pareto_front(o), S33.pareto_front(o, strict=True)
        assert not (f & ~fs).any()
        for i in range(25):
            dominated = any((o[j] <= o[i]).all() and (o[j] < o[i]).any() for j in range(25))
            assert f[i] == (not dominated)


def test_order_tie_rule():
    nodes = np.array([5, 3, 9, 1, 2])
    p_opt = np.array([0.0, 0.0, 0.0, 0.1, 0.0])
    cov = np.array([0.5, 0.7, 0.5, 0.9, 0.5])
    assert S33.pt_order(nodes, p_opt, cov).tolist() == [3, 2, 5, 9, 1]


def test_pareto_testing_prefix_and_zero_acceptance_stop():
    m = np.zeros((18, 20), int)
    k = np.zeros((18, 20), int)
    shots = np.full((18, 20), 64.0)
    # three Pareto configurations at nodes 7, 30, 200 (risk / coverage trade-off; D_opt p-values about 2e-10, 1e-4 and 0.03
    # at alpha 0.2), node 201 dominated by node 7 (same coverage and shots, higher risk), the others without acceptance
    m.flat[7], k.flat[7] = 100, 0
    m.flat[30], k.flat[30] = 200, 20
    m.flat[200], k.flat[200] = 300, 45
    m.flat[201], k.flat[201] = 100, 30
    pte = np.ones(360)
    pte[7], pte[30], pte[200] = 0.001, 0.05, 0.5                # delta: 0.001, 0.05 pass; delta/3: 0.05 fails
    r = S33.pareto_testing(m, k, 400, shots, pte, 0.2)
    assert r["n_eligible"] == 4 and r["n_pareto"] == 3 and r["order_nodes"] == [7, 30, 200]
    assert r["prefix_len"] == {"d": 2, "d3": 1}
    assert r["_masks"]["d"].reshape(-1)[[7, 30]].all() and r["_masks"]["d"].sum() == 2 and r["_masks"]["d3"].sum() == 1
    pte[30] = 1.0                                               # acceptance 0 on D_testing -> p = 1 -> stop
    assert S33.pareto_testing(m, k, 400, shots, pte, 0.2)["prefix_len"] == {"d": 1, "d3": 1}
    empty = S33.pareto_testing(np.zeros((18, 20), int), np.zeros((18, 20), int), 400, shots, pte, 0.2)
    assert empty["n_pareto"] == 0 and empty["prefix_len"] == {"d": 0, "d3": 0}


def test_split_reproducibility():
    for n, seed, rho in ((1500, 0, 0.5), (10000, 7, 0.25), (6000, 19, 0.75)):
        a = S33.split_indices(n, seed, rho)
        b = S33.split_indices(n, seed, rho)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
        assert len(a[0]) == math.floor(rho * n) and len(a[0]) + len(a[1]) == n
        assert np.array_equal(np.sort(np.concatenate([a[0], a[1]])), np.arange(n))
        perm = np.random.default_rng(10000 + seed).permutation(n)
        assert np.array_equal(np.concatenate([a[0], a[1]]), perm)
        assert S33.split_indices(n, seed + 1, rho)[2] != a[2]
        assert S33.split_indices(n, seed, 0.5)[2] == S33.split_indices(n, seed, 0.25)[2]   # one permutation per seed


# ------------------------------------------------------------------------------------- per seed and end to end
def test_analyse_seed_on_synthetic_seeds(stored):
    st8 = {r["seed"]: r for r in json.loads((stored / "cc_s8_fs_levels_sb_ts.json").read_text())["per_seed"]}
    for s in SEEDS:
        with np.load(stored / "instances" / f"cc_sb_ts_seed{s}.npz") as d:
            row = S33.analyse_seed(d, s, st8[s])
        assert list(row["procedures"]) == S33.PROCEDURES
        for name, x in row["procedures"].items():
            assert len(x["rejected"]) == 360 and x["rejected"].count("1") == x["n_rejected"]
            assert set(x["by_budget"]) == {str(B) for B in S33.BUDGETS}
        sg, fs = row["procedures"]["sgt_d"], row["references"]["fs_d18"]
        assert all(a >= b for a, b in zip(map(int, sg["rejected"]), map(int, fs["rejected"])))
        assert sg["n_extra_vs_fs_same_level"] == sg["n_rejected"] - fs["n_rejected"]
        for key in S33.PT_KEYS:
            pr = row["pareto"][key]
            assert pr["n_pareto"] == len(pr["order_nodes"]) <= pr["n_pareto_strict_eq5"] <= pr["n_eligible"]
            assert pr["prefix_len"]["d3"] <= pr["prefix_len"]["d"] <= pr["n_pareto"]
            assert row["procedures"][f"pt_{key}_d"]["n_rejected"] == pr["prefix_len"]["d"]
            assert all(pr["p_testing_ordered"][i] <= DELTA for i in range(pr["prefix_len"]["d"]))
            if pr["prefix_len"]["d"] < pr["n_pareto"]:
                assert pr["p_testing_ordered"][pr["prefix_len"]["d"]] > DELTA
        assert row["pareto"]["split0.5"]["n_opt"] == N[1] // 2 and row["pareto"]["dev"]["n_opt"] == N[0]


def _reject_constant(x):
    raise ValueError(f"non-finite constant {x} in the output")


def test_end_to_end(stored, tmp_path):
    od = tmp_path / "out"
    r = _run(stored, od, "--checks-only")
    assert r["regression"]["structural"]["pass"]
    assert not od.exists() or not any(od.iterdir())
    out = _run(stored, od)
    p = od / "cc_s33_procedures_sb_ts.json"
    blob = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    pv = blob["provenance"]
    assert pv["plan_sha256"] == S33.PLAN_SHA256 and pv["audit_sha256_embedded"] == S33.AUDIT_SHA256
    assert blob["regression"]["frozen_files_sha256"]["all_equal_D21_before_and_after"]
    assert set(blob["config"]["deviations_from_pareto_testing_paper"]) == {str(i) for i in range(1, 8)}
    with pytest.raises(SystemExit):
        _run(stored, od)
    sm = out["summary"]
    assert set(sm["procedures"]) == set(S33.PROCEDURES) and set(sm["references"]) == set(S33.REFERENCES)
    for name in S33.PROCEDURES:
        b = sm["procedures"][name]
        ref = "fs_d18" if name.endswith("_d") else "fs_d54"
        assert b["reference_fs"] == ref
        for B in S33.BUDGETS:
            cov_all = [(x["procedures"][name]["by_budget"][str(B)] or {"test_cov": 0.0})["test_cov"] for x in blob["per_seed"]]
            assert b["by_budget"][str(B)]["mean_test_cov_all_seeds"] == pytest.approx(float(np.mean(cov_all)), abs=1e-15)
            assert b["difference_vs_fs"][str(B)]["all_seeds"]["n"] == len(SEEDS)
    assert sm["procedures"]["sgt_d"]["n_seeds_differs_from_fs_same_level"] == sum(
        x["procedures"]["sgt_d"]["differs_from_fs_same_level"] for x in blob["per_seed"])
    _run(stored, od, "--label", "rerun")
    assert (od / "cc_s33_procedures_sb_ts_rerun.json").exists()


def test_tampered_stored_s8_aborts_without_output(stored, tmp_path):
    for proc in ("bonf_d1080", "fs_d18"):
        rd = tmp_path / f"res_{proc}"
        shutil.copytree(stored, rd)
        f = rd / "cc_s8_fs_levels_sb_ts.json"
        b = json.loads(f.read_text())
        b["per_seed"][1]["procedures"][proc]["n_certified"] += 1
        f.write_text(json.dumps(b), encoding="utf-8")
        od = tmp_path / f"out_{proc}"
        with pytest.raises(SystemExit):
            _run(rd, od)
        assert not (od / "cc_s33_procedures_sb_ts.json").exists()


def test_plan_hash_refusal(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(S33, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        _run(stored, tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_worker_pool_equals_inline(stored, tmp_path):
    a = _run(stored, tmp_path / "a", workers="1")
    b = _run(stored, tmp_path / "b", workers="2")
    assert a["summary"] == b["summary"] and a["per_seed"] == b["per_seed"]


def test_runner_registered_third_tag_and_log(stored, tmp_path, monkeypatch):
    import run_s32_s33 as RUN
    rd = tmp_path / "res3"
    shutil.copytree(stored, rd)
    for s in SEEDS:
        shutil.copy(rd / "instances" / f"cc_sb_ts_seed{s}.npz", rd / "instances" / f"cc_mg_ts_seed{s}.npz")
    shutil.copy(rd / "cc_s8_fs_levels_sb_ts.json", rd / "cc_s8_fs_levels_mg_ts.json")
    monkeypatch.setattr(RUN, "THIRD_SEEDS", SEEDS)
    monkeypatch.delitem(S33.TAG_SEEDS, "mg_ts", raising=False)
    monkeypatch.delitem(S33.DATASET, "mg_ts", raising=False)
    od = tmp_path / "o3"
    args = ["--analyses", "s33", "--tags", "mg_ts", "--workers", "1", "--min-free-gb", "0", "--results-dir", str(rd),
            "--out-dir", str(od)]
    RUN.main(args + ["--checks-only"])
    assert not od.exists() or not any(od.iterdir())
    written = RUN.main(args + ["--write-logs"])
    out = json.loads(written[0].read_text(encoding="utf-8"))
    assert out["config"]["role"].startswith("third dataset") and out["config"]["dataset"] == "mg"
    log = (od / "log_s33_procedures.txt").read_text(encoding="utf-8")
    assert "PASS fs_d18, fs_d54, bonf_d360, bonf_d1080 equal the stored S8" in log
    with pytest.raises(SystemExit):
        RUN.main(args + ["--write-logs"])


def test_import_changes_no_frozen_file():
    assert all(v["match"] for v in S17.frozen_state().values())
    assert S33.PLAN_SHA256 == "c6e6656e95525ad95985266d388503c49fad023b8c30d2413d089e533ca21616"
    assert S33.LEVELS["d"]["chain_level"] == A1.DELTA_FWER / 18 == A1.LEVEL_FS
    assert S33.LEVELS["d3"]["chain_level"] == A1.DELTA_FWER / 54 and S33.LEVELS["d3"]["pt_level"] == A1.DELTA_FWER / 3
    assert S33.REFERENCES["bonf_d1080"][1] == A1.DELTA_FWER / 1080 and S33.SPLIT_BASE == 10000
    assert len(S33.PROCEDURES) == 12 and "pt_split0.5_d" in S33.PROCEDURES and "pt_dev_d3" in S33.PROCEDURES
