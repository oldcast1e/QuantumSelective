# -*- coding: utf-8 -*-
"""S33 - other multiple-testing procedures on the same 360 calibration p-values: Holm, sequential graphical testing, and
Pareto Testing (split and development-split forms), each at family-wise levels delta and delta/3.

Plan:  docs/03_protocols/06_audit_response_plan_v16.md section 2 (final; its SHA-256 is checked at the start and at the end of
       every run and the run is refused when it differs)
Audit: docs/05_review/33_fable_audit_plan_v16.md (required changes R5, R6, R7; recommendations 3 and 9; implementer traps 1 to
       7 and 17 to 25)

Common (plan section 2): p-values from A1.config_decisions(p_cal, y_cal, 1000, seed) -> A1.binom_pvalues at the seed's alpha.
  Levels are built as the stored S8 builds them (DELTA_FWER / 18, / 54, / 360, / 1080). Deployment: A1.select_and_deploy
  unmodified, with the full calibration split's acceptance counts and mean shots for every procedure. References: the stored
  results/cc_s8_fs_levels_<tag>.json fs_d18 and bonf_d360 (level delta), fs_d54 and bonf_d1080 (level delta/3).
Procedures:
  (a) holm_d, holm_d3: the 360 p-values in ascending order (np.argsort(kind="stable")), the i-th (from 1) compared with
      DELTA_FWER / (360 - i + 1) or DELTA_FWER / (3 * (360 - i + 1)) (inclusive); stop at the first exceedance.
  (b) sgt_d, sgt_d3: LTT Algorithm 2 (sequential graphical testing). Node = chain x 20 + lambda index; initial level
      DELTA_FWER / 18 or / 54 on the first node of each of the 18 chains (lambda index 19, A1.primary_order); edges: within a
      chain to the next lambda (weight 1), from the last node of a chain (lambda index 0) to the first node of each of the other
      17 chains (1/17 each). Update: delta_j <- delta_j + delta_i g_ij on the remaining nodes and g_kj <- (g_kj + g_ki g_ij) /
      (1 - g_ki g_ik) on remaining k != j. Rules (R5): a zero denominator sets the new weights of node k to 0; rows, columns
      and the diagonal of rejected nodes are 0; "choose any i" is the smallest node number; at every step the sum of the levels
      does not exceed the initial value and every node's outgoing weights sum to at most 1 (checked with a relative tolerance
      of 1e-12 for floating-point summation).
      Reading of the test "p_i <= delta_i": only nodes with a positive level are tested. A node at level 0 is not rejected even
      when its floating-point p-value has underflowed to 0 (the binomial p-value is strictly positive for alpha < 1). This is
      the reading under which the rejection set equals the chainwise fixed-sequence set when no chain is rejected to its end
      (plan section 2 structural check; audit 2.2); the count of such untested nodes is stored per run.
  (c) pt_split<rho>_d, pt_split<rho>_d3, rho in {0.25, 0.5 (representative), 0.75}: permutation
      default_rng(10000 + seed).permutation(n_cal) (this stream is used only for the S33 split); D_opt = the first
      floor(rho n_cal) indices, D_testing = the rest. On D_opt per configuration: risk estimate (errors / acceptances),
      1 - coverage, mean shots (fixed M; ladder: mean of the per-input D_opt shots); among configurations with an acceptance the
      Pareto set under standard dominance (all three <= and one <; exact float equality; equal triples are all kept). Order:
      D_opt p-value A1.binom_pvalues(k_opt, m_opt, alpha) ascending, then D_opt coverage descending, then the enumeration
      number chain x 20 + lambda index ascending (np.lexsort((enum, -cov, p))). Fixed-sequence test along that order on the
      D_testing p-values (acceptance 0 -> p = 1) at level delta or delta/3 (not divided by 18), inclusive.
  (d) pt_dev_d, pt_dev_d3: D_opt = development split (A1.config_decisions(p_dev, y_dev, A1.SEED_DEV, seed); ladder D_opt mean
      shots = the config_decisions cost), D_testing = the full calibration split; otherwise as (c).
  Deviations from the Pareto Testing paper (plan section 2, recorded in config): (1) split ratio not confirmed in the paper;
  (2) binomial p-values instead of Hoeffding-Bentkus; (3) standard dominance instead of eq. (5)'s strict dominance (the size of
  the eq. (5) set is stored); (4) exhaustive comparison of the 360 configurations instead of a multi-objective optimiser with a
  size cap; (5) rejection at p <= level instead of p < delta; (6) final choice by A1.select_and_deploy instead of minimising the
  free objective on D_testing; (7) the D_opt of (d) is the development split.

Regression and structural checks (any failure stops the run without output):
  recomputed fs_d18, fs_d54, bonf_d360, bonf_d1080 (n_certified, by_budget every key, level, chain_prefix_len of fs) equal the
  stored S8 exactly, and alpha and n_cal are equal; the development-split p-values and coverages of (d) equal those returned by
  A1.compute_orders exactly; the ladder per-input calibration shots average to the config_decisions cost exactly. Holm contains
  the Bonferroni set of the same level; the graphical set contains the chainwise fixed-sequence set of the same level and equals
  it when no chain is rejected to its end; the delta set of every procedure contains its delta/3 set (prefix lengths in the same
  order for the Pareto forms); the acceptance and error counts of the two parts of a split add up to the full split.

Usage:  python scripts/20_analysis/cc_s33_procedures.py --tag q12_ts [--workers 2] [--checks-only] [--label X]
Tag registration lives in TAG_SEEDS and DATASET so that a thin runner (run_s32_s33.py) adds the third dataset before main().
Outputs are created exclusively and never overwritten. CPU only (numpy / scipy), one BLAS thread per process.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402  (compare_by_budget)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file, run_tasks, summ)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, interval_side, free_memory_gb)

PLAN = "docs/03_protocols/06_audit_response_plan_v16.md section 2 (S33)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v16.md"
PLAN_SHA256 = "c6e6656e95525ad95985266d388503c49fad023b8c30d2413d089e533ca21616"
AUDIT_REL = "docs/05_review/33_fable_audit_plan_v16.md"
AUDIT_SHA256 = "88824fe0b42ad6c15729e60c1cc7e5935007060395a13849a61c9523f8b73b48"

# ---- tag registration (a thin runner may add entries; nothing else needs to change) -----------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
MAIN_TAGS = ("q12_ts", "sb_ts")

# ---- fixed definitions (plan section 2) -------------------------------------------------------------------------------
NC, NL = A1.N_CHAINS, A1.N_LAM                         # 18 chains x 20 lambda
L = NC * NL                                            # 360 configurations
BUDGETS = list(A1.BUDGETS)
LADDER_C0 = len(A1.FIXED_MS) * A1.N_DSH                # 15
SPLIT_BASE = 10000                                     # default_rng(10000 + seed).permutation(n_cal), the S33 split only
RHOS = (0.25, 0.5, 0.75)
RHO_MAIN = 0.5
TOL_SUM = 1e-12                                        # relative tolerance of the graphical procedure's invariant checks
REFERENCES = {"fs_d18": ("fs", A1.DELTA_FWER / 18), "bonf_d360": ("bonf", A1.DELTA_FWER / 360),
              "fs_d54": ("fs", A1.DELTA_FWER / 54), "bonf_d1080": ("bonf", A1.DELTA_FWER / 1080)}
LEVELS = {"d": {"label": "delta (nominal)", "fs": "fs_d18", "bonf": "bonf_d360", "chain_level": A1.DELTA_FWER / 18,
                "pt_level": A1.DELTA_FWER},
          "d3": {"label": "delta/3 (covers the choice among the three candidate procedures)", "fs": "fs_d54",
                 "bonf": "bonf_d1080", "chain_level": A1.DELTA_FWER / 54, "pt_level": A1.DELTA_FWER / 3}}
PT_KEYS = [f"split{rho}" for rho in RHOS] + ["dev"]
PROCEDURES = (["holm_d", "holm_d3", "sgt_d", "sgt_d3"] + [f"pt_{k}_{lv}" for k in PT_KEYS for lv in LEVELS])
assert NC == 18 and NL == 20 and LADDER_C0 == 15 and A1.POLICIES[-1] == "ladder"
assert A1.DELTA_FWER / (3 * (L - 1 + 1)) == REFERENCES["bonf_d1080"][1] and A1.DELTA_FWER / (L - 1 + 1) == A1.LEVEL_BONF


def proc_level(name: str) -> str:
    return name.rsplit("_", 1)[1]


# ------------------------------------------------------------------------------------- (a) Holm
def holm_thresholds(n: int, level_key: str) -> np.ndarray:
    """Holm thresholds for the i-th smallest p-value (i from 1): DELTA_FWER / (n - i + 1) at level 'd' and
    DELTA_FWER / (3 * (n - i + 1)) at level 'd3' (the first threshold equals delta/1080 exactly for n = 360)."""
    if level_key == "d":
        return np.array([A1.DELTA_FWER / (n - i + 1) for i in range(1, n + 1)])
    if level_key == "d3":
        return np.array([A1.DELTA_FWER / (3 * (n - i + 1)) for i in range(1, n + 1)])
    raise ValueError(level_key)


def holm_reject(p_flat, thresholds) -> np.ndarray:
    """Holm step-down: ascending order (stable), reject while p_(i) <= threshold_i (inclusive), stop at the first exceedance."""
    p = np.asarray(p_flat, dtype=float)
    t = np.asarray(thresholds, dtype=float)
    if p.shape != t.shape:
        raise ValueError("p and thresholds differ in length")
    order = np.argsort(p, kind="stable")
    ok = np.logical_and.accumulate(p[order] <= t)
    out = np.zeros(p.shape, dtype=bool)
    out[order] = ok
    return out


# ------------------------------------------------------------------------------------- (b) sequential graphical testing
def sgt_graph(order=None) -> tuple:
    """Graph of the 18 chains: (G [360, 360], first nodes, last nodes). Node = chain x 20 + lambda index; the testing order in
    each chain is A1.primary_order (lambda descending)."""
    o = A1.primary_order(A1.LAMBDA_GRID) if order is None else np.asarray(order)
    G = np.zeros((L, L))
    first = [c * NL + int(o[c][0]) for c in range(NC)]
    last = [c * NL + int(o[c][-1]) for c in range(NC)]
    for c in range(NC):
        for t in range(NL - 1):
            G[c * NL + int(o[c][t]), c * NL + int(o[c][t + 1])] = 1.0
        for c2 in range(NC):
            if c2 != c:
                G[last[c], first[c2]] = 1.0 / (NC - 1)
    return G, first, last


def sgt_initial_levels(chain_level: float, first) -> np.ndarray:
    w = np.zeros(L)
    w[list(first)] = chain_level
    return w


def _choose(rule: str, cand, p):
    if rule == "lowest":
        return int(cand[0])
    if rule == "highest":
        return int(cand[-1])
    if rule == "smallest_p":
        return int(cand[int(np.argmin(p[cand]))])
    raise ValueError(rule)


def sgt_reject(p_flat, w0, G, choose: str = "lowest") -> dict:
    """LTT Algorithm 2 with the rules of plan section 2 (b). Returns the rejection mask, the final levels and diagnostics."""
    p = np.asarray(p_flat, dtype=float)
    w = np.asarray(w0, dtype=float).copy()
    g = np.asarray(G, dtype=float).copy()
    n = len(p)
    if g.shape != (n, n) or w.shape != (n,):
        raise ValueError("shapes of p, levels and graph differ")
    if (np.diag(g) != 0).any() or (g < 0).any() or (w < 0).any():
        raise ValueError("graph needs a zero diagonal and non-negative weights and levels")
    total0 = float(w.sum())
    if (g.sum(1) > 1.0 + TOL_SUM).any():
        raise ValueError("outgoing weights of a node sum to more than 1")
    active = np.ones(n, dtype=bool)
    rej = np.zeros(n, dtype=bool)
    steps = zero_den = 0
    max_ratio = 1.0 if total0 > 0 else 0.0
    max_out = float(g.sum(1).max()) if n else 0.0
    while True:
        cand = np.flatnonzero(active & (w > 0) & (p <= w))
        if cand.size == 0:
            break
        i = _choose(choose, cand, p)
        rej[i] = True
        active[i] = False
        gi = g[i].copy()
        gki = g[:, i].copy()
        w_new = np.where(active, w + w[i] * gi, 0.0)
        den = 1.0 - gki * gi
        rows = active & (den != 0.0)
        zero_den += int((active & (den == 0.0)).sum())
        g_new = np.zeros_like(g)
        if rows.any():
            g_new[rows] = (g[rows] + np.outer(gki[rows], gi)) / den[rows, None]
        g_new[:, ~active] = 0.0
        g_new[~active, :] = 0.0
        np.fill_diagonal(g_new, 0.0)
        if not (np.isfinite(w_new).all() and np.isfinite(g_new).all()):
            raise SystemExit("internal: graphical procedure produced a non-finite value")
        if (g_new < 0).any() or (w_new < 0).any():
            raise SystemExit("internal: graphical procedure produced a negative weight or level")
        lsum = float(w_new.sum())
        osum = float(g_new.sum(1).max()) if n else 0.0
        if lsum > total0 * (1.0 + TOL_SUM) or osum > 1.0 + TOL_SUM:
            raise SystemExit(f"internal: graphical procedure invariant violated (level sum {lsum!r} vs {total0!r}, outgoing "
                             f"weight {osum!r})")
        if total0 > 0:
            max_ratio = max(max_ratio, lsum / total0)
        max_out = max(max_out, osum)
        w, g = w_new, g_new
        steps += 1
    untested = int((active & (w == 0) & (p <= 0)).sum())
    return {"rejected": rej, "levels": w, "graph": g, "n_steps": steps, "n_zero_denominator_rows": zero_den,
            "max_level_sum_over_initial": max_ratio, "max_outgoing_weight": max_out,
            "n_zero_level_nodes_p0_not_tested": untested}


def full_chains(mask) -> int:
    """Chains whose 20 hypotheses are all rejected."""
    return int(np.asarray(mask, dtype=bool).reshape(NC, NL).all(1).sum())


# ------------------------------------------------------------------------------------- (c), (d) Pareto Testing
def pareto_front(obj, strict: bool = False) -> np.ndarray:
    """Non-dominated rows of obj [P, 3] (minimisation). Standard dominance: a dominates b when a <= b in every objective and
    a < b in at least one (equal rows do not dominate each other). strict=True: eq. (5) of the paper (a < b in every
    objective)."""
    o = np.asarray(obj, dtype=float)
    if o.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    if strict:
        dom = (o[:, None, :] < o[None, :, :]).all(-1)
    else:
        dom = (o[:, None, :] <= o[None, :, :]).all(-1) & (o[:, None, :] < o[None, :, :]).any(-1)
    return ~dom.any(0)


def pt_order_index(nodes, p_opt, cov_opt) -> np.ndarray:
    """Positions (into nodes) of the Pareto-set testing order: D_opt p-value ascending, then D_opt coverage descending, then
    the enumeration number chain x 20 + lambda index ascending (np.lexsort((enum, -cov, p)))."""
    return np.lexsort((np.asarray(nodes), -np.asarray(cov_opt, dtype=float), np.asarray(p_opt, dtype=float)))


def pt_order(nodes, p_opt, cov_opt) -> np.ndarray:
    """Node numbers of the Pareto set in testing order."""
    return np.asarray(nodes)[pt_order_index(nodes, p_opt, cov_opt)]


def pareto_testing(m_opt, k_opt, n_opt: int, shots_opt, p_testing, alpha: float) -> dict:
    """Pareto set on D_opt and its testing order (both independent of the level), and the rejected prefixes on D_testing at
    the two levels. Inputs are [18, 20] arrays (or flat 360)."""
    m = np.asarray(m_opt).reshape(-1)
    k = np.asarray(k_opt).reshape(-1)
    sh = np.asarray(shots_opt, dtype=float).reshape(-1)
    pte = np.asarray(p_testing, dtype=float).reshape(-1)
    elig = np.flatnonzero(m > 0)
    risk = k[elig] / m[elig]
    cov = m[elig] / n_opt
    obj = np.stack([risk, 1.0 - cov, sh[elig]], 1) if len(elig) else np.zeros((0, 3))
    front = pareto_front(obj)
    front_strict = pareto_front(obj, strict=True)
    nodes = elig[front]
    p_opt = A1.binom_pvalues(k[nodes], m[nodes], alpha)
    ix = pt_order_index(nodes, p_opt, cov[front])
    order = nodes[ix]
    p_ord = pte[order]
    prefixes, masks = {}, {}
    for lv, spec in LEVELS.items():
        if len(order):
            rj = A1.fixed_sequence_reject(p_ord[None, :], np.arange(len(order), dtype=np.int64)[None, :], spec["pt_level"])[0]
        else:
            rj = np.zeros(0, dtype=bool)
        pre = int(rj.sum())
        if not rj[:pre].all():
            raise SystemExit("internal: the fixed-sequence rejection is not a prefix")
        mk = np.zeros(L, dtype=bool)
        mk[order[:pre]] = True
        prefixes[lv], masks[lv] = pre, mk.reshape(NC, NL)
    return {"n_eligible": int(len(elig)), "n_pareto": int(len(order)), "n_pareto_strict_eq5": int(front_strict.sum()),
            "order_nodes": [int(x) for x in order],
            "order_configs": [list(A1._cfg(int(x) // NL, int(x) % NL)) for x in order],
            "p_opt_ordered": [float(x) for x in p_opt[ix]], "cov_opt_ordered": [float(x) for x in cov[front][ix]],
            "p_testing_ordered": [float(x) for x in p_ord],
            "prefix_len": prefixes, "_masks": masks}


def split_indices(n_cal: int, seed: int, rho: float) -> tuple:
    """(D_opt indices, D_testing indices, SHA-256 of the permutation) from default_rng(10000 + seed).permutation(n_cal)."""
    perm = np.random.default_rng(SPLIT_BASE + seed).permutation(n_cal)
    n_opt = int(math.floor(rho * n_cal))
    digest = hashlib.sha256(np.ascontiguousarray(perm.astype("<i8")).tobytes()).hexdigest()
    return perm[:n_opt], perm[n_opt:], digest


def ladder_shots(p_cal, seed: int, acc, cost) -> np.ndarray:
    """Per-input calibration shots [3, 20, n] of the 60 ladder configurations (fresh default_rng(1000 + seed) A1.ladder_sim
    record); the means must equal the config_decisions cost and the acceptance must equal config_decisions' exactly."""
    n = p_cal.shape[0]
    out = np.zeros((A1.N_DSH, NL, n))
    traj = A1.ladder_sim(p_cal, np.random.default_rng(A1.SEED_CAL + seed))
    for j, dsh in enumerate(A1.DSHOT_GRID):
        c = LADDER_C0 + j
        for h, lam in enumerate(A1.LAMBDA_GRID):
            a, _p, sh = A1.ladder_decide(traj, lam, dsh)
            if float(sh.mean()) != float(cost[c, h]) or not np.array_equal(a, acc[c, h]):
                raise SystemExit(f"REGRESSION FAILED seed {seed}: ladder record at chain {c}, lambda {float(lam)} differs from "
                                 f"config_decisions")
            out[j, h] = sh
    return out


# ------------------------------------------------------------------------------------- per seed
def mask_string(mask) -> str:
    return "".join("1" if x else "0" for x in np.asarray(mask, dtype=bool).reshape(-1))


def analyse_seed(d, seed: int, stored_s8: dict) -> dict:
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yt = np.asarray(d["y_test"]).astype(int)
    bad = []
    if alpha != stored_s8["alpha"]:
        bad.append(f"alpha {alpha!r} vs stored {stored_s8['alpha']!r}")
    if n_cal != stored_s8["n_cal"]:
        bad.append(f"n_cal {n_cal} vs stored {stored_s8['n_cal']}")
    acc, err, cost = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    m = acc.sum(-1)
    k = err.sum(-1)
    p = A1.binom_pvalues(k, m, alpha)
    o_pri = A1.primary_order(A1.LAMBDA_GRID)

    def deploy(mask):
        return A1.select_and_deploy(mask, m, n_cal, cost, pt, yt, seed, alpha)

    # ---- regression: the four stored reference procedures
    refs, ref_masks = {}, {}
    for name, (kind, level) in REFERENCES.items():
        st = stored_s8["procedures"][name]
        mask = (A1.fixed_sequence_reject(p, o_pri, level) if kind == "fs" else A1.single_config_reject(p, level))
        certified, by = deploy(mask)
        if float(st["level"]) != level:
            bad.append(f"{name}: level {level!r} vs stored {st['level']!r}")
        if len(certified) != st["n_certified"]:
            bad.append(f"{name}: n_certified {len(certified)} vs stored {st['n_certified']}")
        if kind == "fs":
            prefix = {A1.CHAIN_LABELS[c]: int(mask[c].sum()) for c in range(NC)}
            if prefix != st["chain_prefix_len"]:
                bad.append(f"{name}: chain_prefix_len differs from the stored one")
        bad += [f"{name}: {x}" for x in S8.compare_by_budget(by, st["by_budget"])]
        ref_masks[name] = mask
        refs[name] = {"level": level, "n_rejected": int(mask.sum()), "rejected": mask_string(mask), "by_budget": by,
                      "n_full_chains": full_chains(mask)}
    # ---- regression: development split of (d) against A1.compute_orders
    pdv, ydv = np.asarray(d["p_exact_dev"]), np.asarray(d["y_dev"]).astype(int)
    acc_d, err_d, cost_d = A1.config_decisions(pdv, ydv, A1.SEED_DEV, seed)
    m_d, k_d = acc_d.sum(-1), err_d.sum(-1)
    del acc_d, err_d
    p_dev = A1.binom_pvalues(k_d, m_d, alpha)
    cov_dev = m_d / len(ydv)
    _o1, _o2, dp_ref, dc_ref = A1.compute_orders(d, seed, alpha)
    if not (np.array_equal(p_dev, dp_ref) and np.array_equal(cov_dev, dc_ref)):
        bad.append("development-split p-values or coverages differ from A1.compute_orders")
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} vs stored S8 / A1.compute_orders (no output written): "
                         + " | ".join(bad[:6]))
    lad_sh = ladder_shots(pc, seed, acc, cost)
    sp = []
    procs, pareto = {}, {}
    # ---- (a) Holm
    for lv in LEVELS:
        mask = holm_reject(p.reshape(-1), holm_thresholds(L, lv)).reshape(NC, NL)
        bmask = ref_masks[LEVELS[lv]["bonf"]]
        if (bmask & ~mask).any():
            sp.append(f"holm_{lv} does not contain {LEVELS[lv]['bonf']}")
        certified, by = deploy(mask)
        procs[f"holm_{lv}"] = {"level_key": lv, "n_rejected": int(mask.sum()), "rejected": mask_string(mask), "by_budget": by,
                               "n_rejected_bonferroni_same_level": int(bmask.sum()), "_mask": mask}
    # ---- (b) sequential graphical testing
    G, first, _last = sgt_graph(o_pri)
    for lv, spec in LEVELS.items():
        r = sgt_reject(p.reshape(-1), sgt_initial_levels(spec["chain_level"], first), G)
        mask = r["rejected"].reshape(NC, NL)
        fmask = ref_masks[spec["fs"]]
        nfull_fs = full_chains(fmask)
        if (fmask & ~mask).any():
            sp.append(f"sgt_{lv} does not contain {spec['fs']}")
        if nfull_fs == 0 and not np.array_equal(mask, fmask):
            sp.append(f"sgt_{lv} differs from {spec['fs']} although no chain is rejected to its end")
        certified, by = deploy(mask)
        procs[f"sgt_{lv}"] = {"level_key": lv, "n_rejected": int(mask.sum()), "rejected": mask_string(mask), "by_budget": by,
                              "n_full_chains": full_chains(mask), "n_full_chains_fs_same_level": nfull_fs,
                              "n_rejected_fs_same_level": int(fmask.sum()),
                              "n_extra_vs_fs_same_level": int((mask & ~fmask).sum()),
                              "differs_from_fs_same_level": bool(not np.array_equal(mask, fmask)),
                              "n_steps": r["n_steps"], "n_zero_denominator_rows": r["n_zero_denominator_rows"],
                              "max_level_sum_over_initial": r["max_level_sum_over_initial"],
                              "max_outgoing_weight": r["max_outgoing_weight"],
                              "n_zero_level_nodes_p0_not_tested": r["n_zero_level_nodes_p0_not_tested"], "_mask": mask}
    # ---- (c) split form
    shots_full = np.asarray(cost, dtype=float)
    for rho in RHOS:
        key = f"split{rho}"
        i_opt, i_te, digest = split_indices(n_cal, seed, rho)
        m_o, k_o = acc[..., i_opt].sum(-1), err[..., i_opt].sum(-1)
        m_t, k_t = acc[..., i_te].sum(-1), err[..., i_te].sum(-1)
        if not (np.array_equal(m_o + m_t, m) and np.array_equal(k_o + k_t, k)):
            sp.append(f"{key}: acceptance or error counts of the two parts do not add up to the full split")
        sh_o = shots_full.copy()
        sh_o[LADDER_C0:] = lad_sh[..., i_opt].mean(-1)
        res = pareto_testing(m_o, k_o, len(i_opt), sh_o, A1.binom_pvalues(k_t, m_t, alpha), alpha)
        res.update({"rho": rho, "n_opt": int(len(i_opt)), "n_testing": int(len(i_te)), "permutation_sha256": digest})
        pareto[key] = res
    # ---- (d) development-split form
    res = pareto_testing(m_d, k_d, len(ydv), np.asarray(cost_d, dtype=float), p, alpha)
    res.update({"n_opt": int(len(ydv)), "n_testing": n_cal})
    pareto["dev"] = res
    for key, res in pareto.items():
        if res["prefix_len"]["d3"] > res["prefix_len"]["d"]:
            sp.append(f"pt_{key}: the delta/3 prefix is longer than the delta prefix")
        for lv in LEVELS:
            mask = res["_masks"][lv]
            certified, by = deploy(mask)
            procs[f"pt_{key}_{lv}"] = {"level_key": lv, "n_rejected": int(mask.sum()), "rejected": mask_string(mask),
                                       "by_budget": by, "prefix_len": res["prefix_len"][lv], "pareto_key": key,
                                       "_mask": mask}
    for base in ("holm", "sgt") + tuple(f"pt_{k}" for k in PT_KEYS):
        if (procs[f"{base}_d3"]["_mask"] & ~procs[f"{base}_d"]["_mask"]).any():
            sp.append(f"{base}: the delta/3 set is not contained in the delta set")
    if sp:
        raise SystemExit(f"STRUCTURAL CHECK FAILED seed {seed} (no output written): " + " | ".join(sp[:6]))
    for x in procs.values():
        del x["_mask"]
    for x in pareto.values():
        del x["_masks"]
    return {"seed": seed, "alpha": alpha, "n_cal": n_cal, "n_dev": int(len(ydv)), "n_test": int(len(yt)),
            "references": refs, "procedures": {name: procs[name] for name in PROCEDURES}, "pareto": pareto}


# ------------------------------------------------------------------------------------- worker task
def seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    return analyse_seed(d, seed, t["stored_s8"])


# ------------------------------------------------------------------------------------- summaries
def paired_summary(values) -> dict:
    """Mean and two-sided 95% t interval of same-seed differences (plan section 0 item 8). When every difference is the same
    (standard deviation 0) no interval is computed and the status reads 'all seeds: difference 0' (or that value)."""
    x = [float(v) for v in values]
    if not x:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "status": "no seeds", "interval_side": None}
    s = S17.summ(x)
    out = {"n": s["n"], "mean": s["mean"], "sd": s["sd"], "ci95_t": s["ci95_t"], "status": "computed",
           "n_positive": int(sum(v > 0 for v in x)), "n_negative": int(sum(v < 0 for v in x)),
           "n_zero": int(sum(v == 0 for v in x))}
    if s["n"] < 2:
        out.update({"ci95_t": None, "status": "n < 2: no interval"})
    elif len(set(x)) == 1 or s["sd"] == 0:
        out.update({"sd": 0.0, "ci95_t": None,
                    "status": ("all seeds: difference 0" if x[0] == 0 else f"all seeds: the same difference {x[0]!r}")})
    out["interval_side"] = S21.interval_side(out["ci95_t"]) if out["ci95_t"] is not None else None
    return out


def _mean(v):
    v = [float(x) for x in v]
    return float(np.mean(v)) if v else None


def _cov0(x):
    return x["test_cov"] if x is not None else 0.0


def _budget_block(rows: list, get) -> dict:
    out = {}
    for B in BUDGETS:
        pairs = [(r, get(r)["by_budget"].get(str(B))) for r in rows]
        dep = [(r, x) for r, x in pairs if x is not None]
        cnt = {}
        for _r, x in dep:
            cnt[x["policy"]] = cnt.get(x["policy"], 0) + 1
        out[str(B)] = {"deployed_seeds": len(dep), "undeployed_seeds": [r["seed"] for r, x in pairs if x is None],
                       "selection_counts": cnt,
                       "mean_test_cov_all_seeds": float(np.mean([_cov0(x) for _r, x in pairs])),
                       "mean_test_cov_deployed": _mean([x["test_cov"] for _r, x in dep]),
                       "n_test_risk_at_or_below_alpha": int(sum(x["test_risk"] is not None and x["test_risk"] <= r["alpha"]
                                                                for r, x in dep)),
                       "n_test_risk_undefined": int(sum(x["test_risk"] is None for _r, x in dep))}
    return out


def _paired(rows: list, name: str, ref: str) -> dict:
    out = {}
    for B in BUDGETS:
        xs = [(r["procedures"][name]["by_budget"].get(str(B)), r["references"][ref]["by_budget"].get(str(B))) for r in rows]
        out[str(B)] = {"all_seeds": paired_summary([_cov0(a) - _cov0(b) for a, b in xs]),
                       "both_deployed": paired_summary([a["test_cov"] - b["test_cov"] for a, b in xs
                                                        if a is not None and b is not None]),
                       "n_seeds_same_configuration": int(sum(
                           (a is None and b is None) or (a is not None and b is not None and
                                                         (a["policy"], a["lambda"], a["dshot"]) ==
                                                         (b["policy"], b["lambda"], b["dshot"])) for a, b in xs))}
    return out


def summarise(rows: list) -> dict:
    refs = {name: {"level": REFERENCES[name][1], "mean_n_rejected": _mean([r["references"][name]["n_rejected"] for r in rows]),
                   "n_seeds_with_full_chain": int(sum(r["references"][name]["n_full_chains"] > 0 for r in rows)),
                   "by_budget": _budget_block(rows, lambda r, n=name: r["references"][n])} for name in REFERENCES}
    procs = {}
    for name in PROCEDURES:
        lv = proc_level(name)
        spec = LEVELS[lv]
        blk = {"level_key": lv, "level_label": spec["label"], "reference_fs": spec["fs"], "reference_bonf": spec["bonf"],
               "mean_n_rejected": _mean([r["procedures"][name]["n_rejected"] for r in rows]),
               "n_rejected_by_seed": {str(r["seed"]): r["procedures"][name]["n_rejected"] for r in rows},
               "by_budget": _budget_block(rows, lambda r, n=name: r["procedures"][n]),
               "difference_vs_fs": _paired(rows, name, spec["fs"]),
               "difference_vs_bonf": _paired(rows, name, spec["bonf"])}
        if name.startswith("sgt_"):
            blk["n_seeds_differs_from_fs_same_level"] = int(sum(r["procedures"][name]["differs_from_fs_same_level"]
                                                                for r in rows))
            blk["seeds_differs_from_fs_same_level"] = [r["seed"] for r in rows
                                                       if r["procedures"][name]["differs_from_fs_same_level"]]
            blk["n_seeds_with_full_chain"] = int(sum(r["procedures"][name]["n_full_chains"] > 0 for r in rows))
            blk["mean_n_extra_vs_fs_same_level"] = _mean([r["procedures"][name]["n_extra_vs_fs_same_level"] for r in rows])
            blk["n_zero_level_nodes_p0_not_tested_total"] = int(sum(r["procedures"][name]["n_zero_level_nodes_p0_not_tested"]
                                                                   for r in rows))
            blk["max_level_sum_over_initial"] = max(r["procedures"][name]["max_level_sum_over_initial"] for r in rows)
        if name.startswith("pt_"):
            key = name[3:].rsplit("_", 1)[0]
            blk["mean_prefix_len"] = _mean([r["procedures"][name]["prefix_len"] for r in rows])
            blk["mean_n_pareto"] = _mean([r["pareto"][key]["n_pareto"] for r in rows])
            blk["mean_n_pareto_strict_eq5"] = _mean([r["pareto"][key]["n_pareto_strict_eq5"] for r in rows])
        procs[name] = blk
    return {"n_seeds": len(rows), "references": refs, "procedures": procs}


# ------------------------------------------------------------------------------------- driver helpers
def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def json_safe(obj):
    """Non-finite floats to None (the output is written with allow_nan=False); returns (object, number converted)."""
    n = 0

    def rec(x):
        nonlocal n
        if isinstance(x, float) and not math.isfinite(x):
            n += 1
            return None
        if isinstance(x, dict):
            return {k: rec(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [rec(v) for v in x]
        return x
    out = rec(obj)
    return out, n


def _stored_rows(path: Path, seeds: list):
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != list(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {list(seeds)}")
    return blob, rows


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def build_parser():
    ap = argparse.ArgumentParser(description="S33: Holm, graphical and Pareto Testing procedures on the same 360 p-values")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S8 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="writes cc_s33_procedures_<tag>_<label>.json (a repeated run)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression and structural checks only; nothing new is printed and nothing is written")
    return ap


DEVIATIONS = {
    "1": "the split ratio is not confirmed in the Pareto Testing paper (rho = 0.5 representative; 0.25 and 0.75 also)",
    "2": "the paper uses Hoeffding-Bentkus p-values; here the binomial p-values of the main procedure",
    "3": "the paper's eq. (5) counts only strict dominance in every objective; here the standard definition (all <= and one "
         "<); the size of the eq. (5) set is stored as n_pareto_strict_eq5",
    "4": "the paper uses a multi-objective optimiser with a size cap; here all 360 configurations are compared",
    "5": "the paper's fixed-sequence test rejects at p < delta; here p <= level as in the main procedure",
    "6": "the paper minimises the free objective on D_testing over the rejected set; here A1.select_and_deploy (largest full "
         "calibration coverage among full calibration mean shots <= B)",
    "7": "the D_opt of the development-split form is the development split, not a part of the calibration split; the "
         "development split does not overlap the calibration split, and its earlier use for alpha and checkpoint selection "
         "affects only the quality of the order"}


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    out_path = od / (f"cc_s33_procedures_{tag}" + (f"_{a.label}" if a.label else "") + ".json")
    if out_path.exists() and not a.checks_only:
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    plan_sha = check_plan()
    fz0 = S17.frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    script_sha = S17.sha256_file(Path(__file__))
    seeds = list(TAG_SEEDS[tag])
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {seeds}")
    s8_path = rd / f"cc_s8_fs_levels_{tag}.json"
    _blob, s8_rows = _stored_rows(s8_path, seeds)
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S33 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={thread_env()} | free memory "
        f"{mem0} GB | plan SHA-256 matches | {'CHECKS ONLY' if a.checks_only else 'full run'} | start {t_start}")
    tasks = [{"h": "-", "seed": s, "dump": str(dumps[s]),
              "stored_s8": {"alpha": s8_rows[s]["alpha"], "n_cal": s8_rows[s]["n_cal"],
                            "procedures": {n: s8_rows[s]["procedures"][n] for n in REFERENCES}}} for s in seeds]
    res = S17.run_tasks(seed_task, tasks, a.workers, "seeds", log)
    rows = [res[("-", s)] for s in seeds]
    # ---- every per-seed regression and structural check has passed (a failed check raised before this line)
    regression = {
        "references_equal_stored_S8": {
            "procedures": list(REFERENCES),
            "compared": "n_certified, by_budget (every key, exact) for every seed and budget, level, chain_prefix_len (fs), "
                        "alpha, n_cal vs cc_s8_fs_levels_<tag>.json per_seed[].procedures", "n_seeds": len(rows),
            "exact": True, "pass": True},
        "dev_split_pvalues_and_coverages_equal_A1_compute_orders": {"n_seeds": len(rows), "exact": True, "pass": True},
        "ladder_cal_shots_equal_config_decisions": {"n_configurations": 60 * len(rows), "exact": True, "pass": True},
        "structural": {"holm_contains_bonferroni_same_level": True, "sgt_contains_fs_same_level": True,
                       "sgt_equals_fs_without_full_chain": True, "level_delta_contains_delta_over_3": True,
                       "pt_prefix_delta_over_3_at_most_delta": True, "split_parts_add_up": True,
                       "sgt_invariants_each_step": True, "pass": True}}
    log(f"  PASS fs_d18, fs_d54, bonf_d360, bonf_d1080 equal the stored S8 exactly ({len(rows)} seeds x {len(BUDGETS)} "
        f"budgets); development-split p-values and coverages equal A1.compute_orders; structural checks pass")
    if a.checks_only:
        log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
        return {"regression": regression}
    summary = summarise(rows)
    fz1 = S17.frozen_state()
    if not all(v_["match"] for v_ in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v_ in fz1.items() if not v_["match"]))
    if S17.sha256_file(Path(__file__)) != script_sha or S17.sha256_file(ROOT / PLAN_REL) != PLAN_SHA256:
        raise SystemExit("ABORT (no output written): the script or the plan changed during the run")
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True}
    mh = S17.module_hashes()
    mh["sha256"][Path(__file__).name] = script_sha
    audit_sha = S17.sha256_file(ROOT / AUDIT_REL) if (ROOT / AUDIT_REL).exists() else None
    config = {
        "tag": tag, "dataset": DATASET.get(tag), "plan": PLAN, "audit": AUDIT_REL, "seeds": seeds,
        "role": ("confirmation seeds: descriptive values (already opened test split; no verdict is re-judged)"
                 if tag.endswith("_cf") else ("main tag: descriptive values on the already opened test split" if tag in MAIN_TAGS
                                              else "third dataset: descriptive values, not a judged item (D44 verdict "
                                                   "unchanged)")),
        "purpose": "computation only: the main procedure is not changed by any result; how the values enter the manuscript "
                   "is decided by the user after the report (plan section 5, S33)",
        "pvalues": "A1.config_decisions(p_cal, y_cal, 1000, seed) -> A1.binom_pvalues at the seed's alpha",
        "levels": {lv: {"label": s["label"], "chain_level": s["chain_level"], "pt_level": s["pt_level"],
                        "reference_fs": s["fs"], "reference_bonf": s["bonf"]} for lv, s in LEVELS.items()},
        "references": {n: {"kind": v[0], "level": v[1]} for n, v in REFERENCES.items()},
        "procedures": PROCEDURES,
        "holm": "ascending order np.argsort(kind='stable'); i-th (from 1) vs DELTA_FWER / (360 - i + 1) (delta) or "
                "DELTA_FWER / (3 * (360 - i + 1)) (delta/3), inclusive; stop at the first exceedance",
        "sgt": "LTT Algorithm 2; node = chain x 20 + lambda index; initial level DELTA_FWER/18 or /54 at the first node of "
               "every chain (lambda index 19); edges: next lambda in the chain (1), last node (lambda index 0) to the first "
               "node of each other chain (1/17); zero denominator -> the new weights of node k are 0; rejected rows, columns "
               "and the diagonal are 0; choose the smallest node number; invariants (level sum <= initial, outgoing weight "
               "<= 1) checked at every step with relative tolerance 1e-12; only nodes with a positive level are tested (a "
               "node at level 0 with a p-value that underflowed to 0 is not rejected; count stored)",
        "pareto_testing": "split: default_rng(10000 + seed).permutation(n_cal) (used only for the S33 split permutation), "
                          "D_opt = first floor(rho n_cal), rho in {0.25, 0.5 (representative), 0.75}; dev: D_opt = "
                          "development split (A1.config_decisions(p_dev, y_dev, 3000, seed)), D_testing = full calibration "
                          "split. Objectives on D_opt: errors/acceptances, 1 - coverage, mean shots (fixed M; ladder: "
                          "per-input D_opt shots / config_decisions cost for dev); Pareto set among configurations with an "
                          "acceptance (standard dominance, exact equality, equal triples kept); order "
                          "np.lexsort((enum, -cov_opt, p_opt)); fixed-sequence test on the D_testing p-values (acceptance 0 "
                          "-> 1) at delta or delta/3 (not divided by 18), inclusive; alpha = the seed's main alpha",
        "deviations_from_pareto_testing_paper": DEVIATIONS,
        "naming_in_manuscript": "Pareto Testing's Pareto filtering and ordering applied to this paper's p-values and "
                                "selection rule",
        "selection": "A1.select_and_deploy (unmodified) with the full calibration acceptance counts and mean shots for every "
                     "procedure (the whole rejected set is simultaneously valid, so any choice keeps the guarantee)",
        "rejected_string": "360 characters in node order chain x 20 + lambda index ('1' = rejected)",
        "budgets": BUDGETS, "delta": A1.DELTA_FWER, "alpha_scale": A1.ALPHA_SCALE,
        "streams": {"cal": "fresh default_rng(1000 + seed) per policy (A1.config_decisions); ladder shots per input from a "
                           "fresh default_rng(1000 + seed) A1.ladder_sim record",
                    "dev": "fresh default_rng(3000 + seed) per policy (A1.SEED_DEV)",
                    "split": "default_rng(10000 + seed).permutation(n_cal), only for the S33 split permutation",
                    "test": "fresh default_rng(2000 + seed) per deployed configuration (A1.select_and_deploy)"},
        "coverage_convention": "mean test coverage over all seeds with 0 where nothing is deployed (main value) and over the "
                               "deployed seeds",
        "paired_interval": "same-seed difference against the level-matched fs and bonf references, two-sided 95% t interval "
                           "over seeds; all seeds (coverage 0 when not deployed, main value) and the seeds deployed by both; "
                           "every difference equal (sd 0) -> no interval ('all seeds: difference 0' or that value)",
        "held": "test risk <= alpha among deployments (undefined test risk is not counted)"}
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv[1:]),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "thread_env": thread_env(), "workers": a.workers,
                          "free_memory_gb_at_start": mem0,
                          "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256,
                          "audit_sha256": audit_sha, "audit_sha256_embedded": AUDIT_SHA256,
                          "modules": mh, "stored_file_sha256": {s8_path.name: S17.sha256_file(s8_path)},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    out, n_conv = json_safe(out)
    out["provenance"]["non_finite_values_converted_to_null"] = n_conv
    S21.write_exclusive(out_path, out)
    for name in PROCEDURES:
        s = summary["procedures"][name]
        b = s["by_budget"]["256"]
        log(f"  {name:<16} rejections {s['mean_n_rejected']:.1f} | B=256 deployed {b['deployed_seeds']} cov (all seeds) "
            f"{b['mean_test_cov_all_seeds']:.4f}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
