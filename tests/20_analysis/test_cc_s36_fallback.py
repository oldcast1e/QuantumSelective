# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s36_fallback.py and cc_s36_fwer_check.py (S36, plan v18 section 2 and section 6).

Synthetic arrays and dumps only; the stored S8, S33, S34, S35b inputs of the end-to-end tests are built by the project's own
functions on synthetic dumps (no real result file is read).
  * fallback_reject: a hand-computed 2 x 4 example (rejections and test levels, order mapping), later nodes are tested after a
    failure, the passed level returns to 0 after a failure, a node at level 0 and NaN p-values are not rejected
  * init_levels exactness and chain sums; w = 1 equals A1.fixed_sequence_reject; w = 0 contains Bonferroni; equality with
    S33.sgt_reject on a graph without edges between chains (1,000 random small families plus full 18 x 20 families, the three
    choice rules); monotonicity in the level
  * the exact FWER expressions of the four synthetic scenarios against an exhaustive computation on small chains, the chunked
    draws equal one call, the cell judgement
  * the unit population counters equal S35b.simulate_design's (iid) on a small population, the per-seed regression (a) to (d)
  * end to end: checks-only writes nothing, a full run writes once (allow_nan=False) and refuses to overwrite, a tampered stored
    S8 or S35b value aborts without output, the plan-hash refusal
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools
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
import cc_s33_procedures as S33  # noqa: E402
import cc_s34_prior_threshold as S34  # noqa: E402
import cc_s35_design_validity as S35b  # noqa: E402
import cc_s36_fallback as S36  # noqa: E402
import cc_s36_fwer_check as FW  # noqa: E402

DELTA = A1.DELTA_FWER
O = S36.O_PRI


# ------------------------------------------------------------------------------------- helpers
def _chain_graph_small(C: int, H: int) -> np.ndarray:
    """Within-chain edges t -> t + 1 (weight 1) for the identity order, nodes c * H + t."""
    G = np.zeros((C * H, C * H))
    for c in range(C):
        for t in range(H - 1):
            G[c * H + t, c * H + t + 1] = 1.0
    return G


def _random_p(rng, shape, nan_share=0.02):
    """p-values with many small values, exact zeros and ones, and some NaN."""
    u = rng.random(shape)
    p = np.where(rng.random(shape) < 0.5, u * 0.02, u)
    p = np.where(rng.random(shape) < 0.03, 0.0, p)
    p = np.where(rng.random(shape) < 0.02, 1.0, p)
    return np.where(rng.random(shape) < nan_share, np.nan, p)


def _dump(path: Path, s: int, n=(400, 1500, 1200)):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        q = np.where(rng.random(m) < 0.55, rng.beta(0.15, 0.15, m), rng.uniform(0.25, 0.75, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


# ------------------------------------------------------------------------------------- fallback_reject
def test_hand_example_two_chains():
    init = np.array([[0.04, 0.02, 0.02, 0.02], [0.04, 0.02, 0.02, 0.02]])
    order = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
    p = np.array([[0.05, 0.03, 0.01, 0.025], [0.5, 0.019, 0.03, 0.04]])
    rej, lev = S36.fallback_reject(p, order, init)
    assert rej.tolist() == [[False, False, True, True], [False, True, True, True]]
    np.testing.assert_allclose(lev[0], [0.04, 0.02, 0.02, 0.04], rtol=0, atol=1e-15)
    np.testing.assert_allclose(lev[1], [0.10, 0.08, 0.06, 0.04], rtol=0, atol=1e-15)


def test_later_nodes_tested_and_reset_after_failure():
    init = np.array([[0.04, 0.02, 0.02, 0.02]])
    order = np.array([[0, 1, 2, 3]])
    rej, lev = S36.fallback_reject(np.array([[0.01, 0.9, 0.03, 0.5]]), order, init)
    assert rej.tolist() == [[True, False, False, False]]
    assert lev[0, 1] == 0.04 + 0.02 and lev[0, 2] == 0.02          # reset: node 2 is tested at its own level only
    rej2, _ = S36.fallback_reject(np.array([[0.9, 0.9, 0.9, 0.015]]), order, init)
    assert rej2.tolist() == [[False, False, False, True]]          # a later node is rejected after three failures


def test_level_zero_and_nan_not_rejected():
    order = np.array([[0, 1, 2, 3]])
    rej, lev = S36.fallback_reject(np.array([[0.5, 0.0, 0.0, 0.0]]), order, np.array([[0.1, 0.0, 0.0, 0.0]]))
    assert not rej.any() and lev[0, 1:].tolist() == [0.0, 0.0, 0.0]
    rej, _ = S36.fallback_reject(np.array([[np.nan, 0.01, np.nan, 0.02]]), order, np.full((1, 4), 0.025))
    assert rej.tolist() == [[False, True, False, True]]


def test_input_validation():
    with pytest.raises(ValueError):
        S36.fallback_reject(np.zeros((1, 3)), np.array([[0, 0, 1]]), np.zeros((1, 3)))
    with pytest.raises(TypeError):
        S36.fallback_reject(np.zeros((1, 3)), np.array([[0.0, 1.0, 2.0]]), np.zeros((1, 3)))
    with pytest.raises(ValueError):
        S36.fallback_reject(np.zeros((1, 3)), np.array([[0, 1, 2]]), -np.ones((1, 3)))
    with pytest.raises(ValueError):
        S36.init_levels(1.5, 0.1, 0.005)


def test_init_levels_exact():
    for lv in ("d", "d3"):
        L, e = S36.LEVELS[lv]["L"], S36.LEVELS[lv]["e"]
        a1 = S36.init_levels(1.0, L, e)
        assert (a1[:, 0] == L).all() and (a1[:, 1:] == 0.0).all()
        a0 = S36.init_levels(0.0, L, e)
        assert (a0 == e).all()
        for w in S36.WEIGHTS:
            a = S36.init_levels(w, L, e)
            assert a.shape == (18, 20) and S36.chain_sum_rel_error(a, L) <= 1e-12
            assert abs(a.sum() - 18 * L) <= 1e-12 * 18 * L
    assert S36.proc_name(0.0, "d3") == "fb_w0_d3" and S36.proc_name(0.25, "d") == "fb_w0.25_d"
    assert S36.proc_name(1.0, "d3") == "fb_w1_d3" and len(S36.PROCEDURES) == 10


def test_w1_equals_fixed_sequence_and_w0_contains_bonferroni():
    rng = np.random.default_rng(1)
    p = _random_p(rng, (300, 18, 20))
    for lv, spec in S36.LEVELS.items():
        r1, _ = S36.fallback_reject(p, O, S36.init_levels(1.0, spec["L"], spec["e"]))
        assert np.array_equal(r1, A1.fixed_sequence_reject(p, O, spec["L"]))
        r0, _ = S36.fallback_reject(p, O, S36.init_levels(0.0, spec["L"], spec["e"]))
        bonf = A1.single_config_reject(p, spec["e"])
        assert not (bonf & ~r0).any()
        assert r1.any() and bonf.any()


def test_batch_equals_single():
    rng = np.random.default_rng(2)
    p = _random_p(rng, (20, 18, 20))
    init = S36.init_levels(0.5, DELTA / 54, DELTA / 1080)
    rb, lb = S36.fallback_reject(p, O, init)
    for i in range(20):
        r, lv = S36.fallback_reject(p[i], O, init)
        assert np.array_equal(r, rb[i]) and np.array_equal(lv, lb[i])


def test_equals_sgt_reject_small_random_1000():
    """1,000 random small families (chains 3 x nodes 5, identity order) with levels large enough to reject often."""
    rng = np.random.default_rng(3)
    C, H = 3, 5
    G = _chain_graph_small(C, H)
    order = np.tile(np.arange(H), (C, 1))
    n_rej = 0
    for i in range(1000):
        w = [0.0, 0.25, 0.5, 0.75][i % 4]
        L = float(rng.choice([0.05, 0.2, 0.6]))
        e = L / H
        init = S36.init_levels(w, L, e, n_chains=C, n_nodes=H)
        p = _random_p(rng, (C, H), nan_share=0.05) * float(rng.choice([1.0, 5.0, 20.0]))
        p = np.where(np.isnan(p), np.nan, np.minimum(p, 1.0))
        rej, lev = S36.fallback_reject(p, order, init)
        rule = S36.SGT_RULES[i % 3]
        r = S33.sgt_reject(p.reshape(-1), S36.node_levels(init, order), G, choose=rule)
        assert np.array_equal(r["rejected"].reshape(C, H), rej), (i, w, L, rule)
        keep = ~rej
        np.testing.assert_allclose(r["levels"].reshape(C, H)[keep], lev[keep], rtol=1e-12, atol=0)
        n_rej += int(rej.sum())
    assert n_rej > 2000


def test_equals_sgt_reject_full_grid():
    """Full 18 x 20 families with the S33 graph without edges between chains, both levels, three rules."""
    rng = np.random.default_rng(4)
    Gc, _f, last = S36.chain_graph()
    assert (Gc[last] == 0).all() and np.isclose(Gc.sum(), 18 * 19)
    for i in range(6):
        p = _random_p(rng, (18, 20))
        lv = ("d", "d3")[i % 2]
        spec = S36.LEVELS[lv]
        for w in (0.0, 0.25, 0.5, 0.75):
            init = S36.init_levels(w, spec["L"], spec["e"])
            rej, lev = S36.fallback_reject(p, O, init)
            for rule in S36.SGT_RULES[: (3 if i < 2 else 1)]:
                r = S33.sgt_reject(p.reshape(-1), S36.node_levels(init, O), Gc, choose=rule)
                assert np.array_equal(r["rejected"].reshape(18, 20), rej)


def test_family_checks_pass_and_regressions_trip(monkeypatch):
    rng = np.random.default_rng(5)
    p = _random_p(rng, (18, 20))
    refs = {n: (A1.fixed_sequence_reject(p, O, S36.ref_level(n)) if k == "fs" else A1.single_config_reject(p, S36.ref_level(n)))
            for n, (k, _lv) in S36.REFERENCES.items()}
    fam = S36.fallback_family(p, refs, {"d3": ("lowest",), "d": ()}, "test")
    assert set(fam["masks"]) == set(S36.PROCEDURES) and fam["checks"]["n_sgt_calls"]["lowest"] == 4
    b = fam["blocking"]["d3"]
    head = p[np.arange(18), O[:, 0]]
    assert b["n_chains_head_not_rejected"] == int((~(head <= DELTA / 54)).sum())
    assert b["n_heads_nan"] == int(np.isnan(head).sum())
    assert b["by_weight"]["1"]["n_minus_fs"] == 0 and b["by_weight"]["1"]["n_not_in_fs"] == 0
    assert b["by_weight"]["0"]["n_bonf_not_in_w"] == 0
    orig = A1.fixed_sequence_reject
    monkeypatch.setattr(S36.A1, "fixed_sequence_reject", lambda pv, o, lv: ~orig(pv, o, lv))
    with pytest.raises(SystemExit, match=r"\(2\)"):
        S36.fallback_family(p, refs, {"d3": (), "d": ()}, "test")
    monkeypatch.setattr(S36.A1, "fixed_sequence_reject", orig)
    orig_b = A1.single_config_reject
    monkeypatch.setattr(S36.A1, "single_config_reject", lambda pv, lv: np.ones(np.shape(pv), bool))
    with pytest.raises(SystemExit, match=r"\(3\)"):
        S36.fallback_family(p, refs, {"d3": (), "d": ()}, "test")
    monkeypatch.setattr(S36.A1, "single_config_reject", orig_b)


def test_monotone_in_level():
    rng = np.random.default_rng(6)
    p = _random_p(rng, (200, 18, 20))
    for w in S36.WEIGHTS:
        lo, _ = S36.fallback_reject(p, O, S36.init_levels(w, DELTA / 54, DELTA / 1080))
        hi, _ = S36.fallback_reject(p, O, S36.init_levels(w, DELTA / 18, DELTA / 360))
        assert not (lo & ~hi).any()


def test_compare_tree():
    bad = []
    assert S36.compare_tree({"a": 1, "b": [0.5, None, True]}, {"a": 1, "b": [0.5, None, True]}, "x", bad) == 0.0 and not bad
    S36.compare_tree({"a": 1.0 + 1e-13}, {"a": 1.0}, "x", bad)
    assert not bad
    S36.compare_tree({"a": 1.0 + 1e-13}, {"a": 1.0}, "x", bad, tol=0.0)
    assert len(bad) == 1
    bad = []
    S36.compare_tree({"a": True}, {"a": 1}, "x", bad)
    S36.compare_tree({"a": 1}, {"b": 1}, "x", bad)
    S36.compare_tree({"a": None}, {"a": 0.0}, "x", bad)
    assert len(bad) == 3


# ------------------------------------------------------------------------------------- synthetic exact values
def _enumerate_fwer(init, false_ord, N=20):
    """Exact FWER of fallback_reject by enumeration: true-null p on the grid (i + 0.5) / N (every level a multiple of 1/N, so
    P(p <= level) is exact), false nulls p = 0."""
    init = np.asarray(init, float)
    f = np.asarray(false_ord, bool)
    C, H = init.shape
    true_pos = [(c, t) for c in range(C) for t in range(H) if not f[c, t]]
    grid = (np.arange(N) + 0.5) / N
    combos = np.array(list(itertools.product(range(N), repeat=len(true_pos))), dtype=np.int64)
    p = np.zeros((len(combos), C, H))
    for j, (c, t) in enumerate(true_pos):
        p[:, c, t] = grid[combos[:, j]]
    order = np.tile(np.arange(H), (C, 1))
    rej, _ = S36.fallback_reject(p, order, init)
    return float((rej & ~f[None]).any(axis=(1, 2)).mean())


def test_exact_expressions_against_enumeration():
    N = 20
    # scenario 1: two chains x two nodes, every null true
    a = np.array([[0.10, 0.05], [0.15, 0.05]])
    f = np.zeros_like(a, bool)
    assert FW.exact_closed(1, a) == pytest.approx(_enumerate_fwer(a, f, N), abs=1e-12)
    assert FW.exact_recursive(a, f) == pytest.approx(FW.exact_closed(1, a), abs=1e-15)
    # scenario 2: one chain x 8 nodes, positions 0..4 false
    a = np.array([[0.10, 0.05, 0.05, 0.0, 0.05, 0.05, 0.10, 0.05]])
    f = np.zeros_like(a, bool)
    f[:, :5] = True
    assert FW.exact_closed(2, a) == pytest.approx(_enumerate_fwer(a, f, N), abs=1e-12)
    assert FW.exact_recursive(a, f) == pytest.approx(FW.exact_closed(2, a), abs=1e-15)
    # scenario 3: two chains x 4 nodes, even positions false (one chain with a zero level at an even position)
    a = np.array([[0.10, 0.05, 0.05, 0.05], [0.15, 0.05, 0.0, 0.05]])
    f = np.zeros_like(a, bool)
    f[:, 0::2] = True
    assert FW.exact_closed(3, a) == pytest.approx(_enumerate_fwer(a, f, N), abs=1e-12)
    assert FW.exact_recursive(a, f) == pytest.approx(FW.exact_closed(3, a), abs=1e-15)


def test_exact_expressions_plan_levels():
    """Closed forms equal the recursion at the plan's levels; w = 1 gives 1 - (1 - L)^18 in scenarios 1 to 3."""
    L, e = DELTA / 54, DELTA / 1080
    for w in S36.WEIGHTS:
        a = S36.init_levels(w, L, e)
        for sc in (1, 2, 3):
            assert FW.exact_recursive(a, FW.false_positions(sc)) == pytest.approx(FW.exact_closed(sc, a), abs=1e-12)
        assert FW.exact_closed(4, a) == pytest.approx(DELTA / 3, abs=1e-15)
    a1 = S36.init_levels(1.0, L, e)
    for sc in (1, 2, 3):
        assert FW.exact_closed(sc, a1) == pytest.approx(1 - (1 - L) ** 18, abs=1e-15)


def test_scenario4_exact_by_grid():
    """Dependent p-values: the error set is the union of disjoint intervals of total length = sum of the initial levels."""
    a = np.array([[0.10, 0.05, 0.05], [0.05, 0.10, 0.05]])
    order = np.tile(np.arange(3), (2, 1))
    off = FW.offsets(a)
    N = 1000
    U = (np.arange(N) + 0.5) / N
    p = np.mod(U[:, None, None] - off[None], 1.0)
    rej, _ = S36.fallback_reject(p, order, a)
    assert int(rej.any(axis=(1, 2)).sum()) == int(round(a.sum() * N))


def test_chunked_draws_equal_one_call():
    R, chunk = 5000, 2000
    one = np.random.default_rng([36000, 1, 1]).random((R, 18, 20))
    rng = np.random.default_rng([36000, 1, 1])
    parts = [rng.random((min(chunk, R - s), 18, 20)) for s in range(0, R, chunk)]
    assert np.array_equal(np.concatenate(parts), one)
    u1 = np.random.default_rng([36000, 4, 2]).random(R)
    rng = np.random.default_rng([36000, 4, 2])
    assert np.array_equal(np.concatenate([rng.random(min(chunk, R - s)) for s in range(0, R, chunk)]), u1)


def test_false_positions_and_offsets():
    f2, f3 = FW.false_positions(2), FW.false_positions(3)
    assert f2.sum() == 18 * 5 and f2[:, :5].all() and f3.sum() == 18 * 10 and f3[:, 0].all() and not f3[:, 1].any()
    nodes = FW.to_nodes(f2)
    assert nodes[np.arange(18), O[:, 0]].all() and not nodes[np.arange(18), O[:, 19]].any()
    off = FW.offsets(np.ones((2, 3)))
    assert off.tolist() == [[0, 1, 2], [3, 4, 5]]


def test_judge_cell():
    ok = FW.judge_cell(660, 20000, 0.0333)
    assert ok["within_4se"] and ok["cp_lower_at_most_family"] and ok["pass"]
    far = FW.judge_cell(1100, 20000, 0.0333)
    assert not far["within_4se"] and not far["pass"]


def test_synthetic_small_run_near_exact():
    """A small run with a key that is not the plan's: every cell within 4 SE of the exact value."""
    for sc in (1, 2, 3, 4):
        for wi, w in ((1, 0.0), (3, 0.5), (5, 1.0)):
            a = S36.init_levels(w, DELTA / 54, DELTA / 1080)
            x = FW.synthetic_errors(sc, wi, w, 4000, 91000)
            assert FW.judge_cell(x, 4000, FW.exact_closed(sc, a))["within_4se"], (sc, w)


# ------------------------------------------------------------------------------------- unit population
def _tiny_population(seed=0, n=(40, 40, 40)):
    rng = np.random.default_rng(70 + seed)
    arrs = {}
    for name, m in zip(("dev", "cal", "test"), n):
        q = np.where(rng.random(m) < 0.6, rng.beta(0.2, 0.2, m), rng.uniform(0.3, 0.7, m)).clip(1e-6, 1 - 1e-6)
        arrs[name] = (np.stack([1 - q, q], 1), (rng.random(m) < q).astype(int))
    p_pool = np.concatenate([arrs["cal"][0], arrs["test"][0]])
    y_pool = np.concatenate([arrs["cal"][1], arrs["test"][1]])
    _pu, _yu, acc, err, _c = S35b.unit_arrays(p_pool, y_pool, seed)
    N_u = len(_yu)
    acc_u = np.ascontiguousarray(acc.reshape(360, N_u).T)
    err_u = np.ascontiguousarray(err.reshape(360, N_u).T)
    n_class = tuple(int((arrs["cal"][1] == y).sum()) for y in (0, 1))
    return S35b.make_population(acc_u, err_u, y_pool, S35b.J, n_class, 0.08)


def test_population_counters_equal_s35b():
    pop = _tiny_population()
    K = 600
    ours = FW.simulate_population(pop, 1, 0, K)
    ref = S35b.simulate_design(pop, "iid", 1, 0, K)["M2"]
    for name in ("fs_d18", "fs_d54", "bonf_d360", S35b.PC):
        assert ours["counters"][name] == ref[name], name
    for k in FW.COUNTERS:
        assert ours["counters"]["fb_w1_d3"][k] == ref["fs_d54"][k]
    assert ours["n_replications_checked_d"] == K
    assert ours["counters"][S35b.PC]["fwer_reps"] > 0


def test_pop_seed_task_regression(tmp_path):
    _dump(tmp_path / "cc_sb_ts_seed0.npz", 0, n=(60, 50, 50))
    K = 300
    st = S35b.seed_task({"dump": str(tmp_path / "cc_sb_ts_seed0.npz"), "seed": 0, "g": 1, "K": K})
    stored = {"N_u": st["N_u"], "alpha": st["alpha"], "K": K, "m2_null_configurations": st["m2_null_configurations"],
              "M2": {n: st["designs"]["iid"]["M2"][n] for n in FW.REG_STORED}}
    t = {"seed": 0, "dump": str(tmp_path / "cc_sb_ts_seed0.npz"), "g": 1, "K": K, "checks_only": False, "stored": stored}
    r = FW.pop_seed_task(t)
    assert r["regression"]["b_c"] == {"applies": True, "pass": True} and r["counters"]["fb_w1_d3"]["fwer_reps"] == \
        stored["M2"]["fs_d54"]["fwer_reps"]
    bad = json.loads(json.dumps(stored))
    bad["M2"][S35b.PC]["fwer_reps"] += 1
    with pytest.raises(SystemExit):
        FW.pop_seed_task({**t, "stored": bad})
    bad = json.loads(json.dumps(stored))
    bad["m2_null_configurations"] = bad["m2_null_configurations"][1:]
    with pytest.raises(SystemExit):
        FW.pop_seed_task({**t, "stored": bad})
    r2 = FW.pop_seed_task({**t, "K": 50})
    assert r2["regression"]["b_c"]["applies"] is False


# ------------------------------------------------------------------------------------- end to end (S36 main)
def _make_inputs(root: Path, tag: str, seeds):
    inst = root / "instances"
    inst.mkdir(parents=True)
    s8_rows, s34_rows = [], []
    for s in seeds:
        _dump(inst / f"cc_{tag}_seed{s}.npz", s)
        d = np.load(inst / f"cc_{tag}_seed{s}.npz")
        row8 = json.loads(json.dumps(S8.analyse_seed(d), allow_nan=False))
        s8_rows.append(row8)
        t34 = {"dump": str(inst / f"cc_{tag}_seed{s}.npz"), "seed": s,
               "stored_s8": {"alpha": row8["alpha"], "n_cal": row8["n_cal"], "fs_d54": row8["procedures"]["fs_d54"]},
               "stored_s27": None, "s14": False}
        s34_rows.append(json.loads(json.dumps(S34.clean(S34.seed_task(t34)["row"]), allow_nan=False)))
    (root / f"cc_s8_fs_levels_{tag}.json").write_text(json.dumps({"per_seed": s8_rows}), encoding="utf-8")
    (root / f"cc_s34_prior_threshold_{tag}.json").write_text(json.dumps({"per_seed": s34_rows}), encoding="utf-8")
    s33 = {"per_seed": [{"seed": s} for s in seeds],
           "summary": {"procedures": {n: {"level_key": S33.proc_level(n), "by_budget": {}} for n in S33.PROCEDURES}}}
    (root / f"cc_s33_procedures_{tag}.json").write_text(json.dumps(s33), encoding="utf-8")


@pytest.fixture(scope="module")
def e2e_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("s36_inputs")
    _make_inputs(root, "q12_ts", [0, 1])
    return root


def test_end_to_end(e2e_inputs, tmp_path, monkeypatch):
    monkeypatch.setitem(S36.TAG_SEEDS, "q12_ts", [0, 1])
    out = tmp_path / "out"
    args = ["--tag", "q12_ts", "--results-dir", str(e2e_inputs), "--out-dir", str(out), "--workers", "1", "--min-free-gb", "0"]
    r = S36.main(args + ["--checks-only"])
    assert r["regression"]["n_seeds"] == 2 and not out.exists()
    calls = r["regression"]["4_equals_S33_sgt_reject_without_inter_chain_edges"]["n_calls"]
    assert calls["overall"] == {"lowest": 16, "highest": 16, "smallest_p": 16}
    monkeypatch.setattr(S36, "sgt_rules_for", lambda tag, s: {"d3": ("lowest",), "d": ()})   # time only (inline worker)
    res = S36.main(args)
    blob = json.loads((out / "cc_s36_fallback_q12_ts.json").read_text(encoding="utf-8"))
    assert (out / "log_s36_fallback_q12_ts.txt").exists()
    assert set(blob) == {"config", "provenance", "regression", "summary", "per_seed"}
    assert blob["provenance"]["plan_sha256"] == S36.PLAN_SHA256
    row = blob["per_seed"][0]
    for st in S36.SETTINGS:
        assert set(row[st]["procedures"]) == set(S36.PROCEDURES)
        w1 = row[st]["procedures"]["fb_w1_d3"]
        assert w1["rejected"] == row[st]["references"]["fs_d54"]["rejected"]
        assert w1["by_budget"] == row[st]["references"]["fs_d54"]["by_budget"] or st == "classwise"
    ri = blob["summary"]["rule_inputs"]
    assert set(ri) >= {"R36_2", "R36_3", "R36_4"} and res is not None
    with pytest.raises(SystemExit):
        S36.main(args)


def test_end_to_end_tampered_stored_s8_aborts(e2e_inputs, tmp_path, monkeypatch):
    monkeypatch.setitem(S36.TAG_SEEDS, "q12_ts", [0, 1])
    root = tmp_path / "in"
    root.mkdir()
    for f in e2e_inputs.iterdir():
        if f.is_file():
            (root / f.name).write_bytes(f.read_bytes())
    (root / "instances").mkdir()
    for f in (e2e_inputs / "instances").iterdir():
        (root / "instances" / f.name).write_bytes(f.read_bytes())
    blob = json.loads((root / "cc_s8_fs_levels_q12_ts.json").read_text(encoding="utf-8"))
    blob["per_seed"][1]["procedures"]["bonf_d1080"]["n_certified"] += 1
    (root / "cc_s8_fs_levels_q12_ts.json").write_text(json.dumps(blob), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        S36.main(["--tag", "q12_ts", "--results-dir", str(root), "--out-dir", str(out), "--workers", "1",
                  "--min-free-gb", "0"])
    assert not (out / "cc_s36_fallback_q12_ts.json").exists()


def test_plan_hash_refusal(monkeypatch, tmp_path):
    monkeypatch.setattr(S36, "PLAN_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED"):
        S36.main(["--tag", "q12_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path), "--checks-only"])


def test_refuses_existing_output(tmp_path):
    (tmp_path / "cc_s36_fallback_q12_ts.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        S36.main(["--tag", "q12_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    (tmp_path / "cc_s36_fwer_synthetic.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        FW.main(["--mode", "synthetic", "--out-dir", str(tmp_path)])


def test_synthetic_main_small(tmp_path, monkeypatch):
    """The synthetic driver with a small R and keys that are not the plan's: writes once, refuses the second time."""
    monkeypatch.setattr(FW, "R_SYN", 3000)
    monkeypatch.setattr(FW, "R_RETRY", 6000)
    monkeypatch.setattr(FW, "KEY_SYN", 91001)
    monkeypatch.setattr(FW, "KEY_RETRY", 91002)
    out = FW.main(["--mode", "synthetic", "--out-dir", str(tmp_path), "--label", "t", "--min-free-gb", "0"])
    blob = json.loads((tmp_path / "cc_s36_fwer_synthetic_t.json").read_text(encoding="utf-8"))
    assert blob["summary"]["pass"] and len(blob["cells"]) == 20 and out is not None
    with pytest.raises(SystemExit, match="already exists"):
        FW.main(["--mode", "synthetic", "--out-dir", str(tmp_path), "--label", "t"])
