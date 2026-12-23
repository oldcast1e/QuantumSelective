# -*- coding: utf-8 -*-
"""S17 - plug-in value of the limiting gap of Proposition 3 and the ladder's coverage gap on the
controlled mixtures (descriptive, no judgement).

Plan:  docs/03_protocols/06_audit_response_plan_v13.md sections 2.1 to 2.5 (S17)
Audit: docs/05_review/20_fable_audit_plan_v13.md (required changes R1 to R4)

Inputs (stored only; no training, no new shot draws except the replay check of plan 2.2 (c)):
  results/cc_e2r_perseed_<tag>.json   per-seed ladder deployment (lambda, delta_shot), mean test shots, gain g
  results/cc_s7_cost_diagnostics_<tag>.json   real-task per-seed S7 fields (lambda, dshot, b_U, d_shots)
  results/instances/cc_<tag>_seed<k>.npz       dumps (exact class probabilities of dev, cal, test)

The test-split mixture probabilities are rebuilt with `cc_e2r_perseed.mix_checked` from ONE generator
default_rng(50000 + seed) consumed in the order dev, cal, test. Three checks must pass or the run aborts without
output (plan 2.2): (a) the hard-component share per (seed, h, split) equals the stored `mixture_checks[].share`;
(b) the seed mean of the test mean margin per h equals the stored `per_h[..][h].old_aggregate.mean_margin`
(1e-12); (c) for every certified (variant, h, seed) `E2.ladder_sim(pt, default_rng(2000 + seed))` +
`E2.ladder_decide` at the stored (lambda, dshot) reproduce the stored test_cov and test_shots (1e-12). The mean
of the stored per-seed g must also equal the stored per_h mean_g.

Per certified (variant, h, seed), (lambda, dshot) = the ladder's deployed configuration (plan 2.3):
  B        = d_shots.B_expected_shots of `cc_s7_cost_diagnostics.analyse_seed` (expected shots, exact DP)
  Lambda   = ln(1/dshot), b = B / Lambda, K = `info_gap(p_test, lambda)` of the test split
  D        = Phi(b) - mean(K >= 1/b)   plug-in value of the limiting gap of Proposition 3 (NOT a bound)
  C_match  = exact ladder coverage - exact coverage of the M = floor(B) fixed read at the same (lambda, dshot)
  C_grid   = exact ladder coverage - exact coverage of the fixed read at the largest grid M in
             {64, 128, 256, 512, 1024} that is <= the STORED test_shots (0 if no such M), same (lambda, dshot)
g is taken from the stored result (no recomputation). The stored test_shots chooses the grid M only.

Per h: mean and two-sided 95% t interval (cc_s6_early_deferral.t_interval) of D, C_match, C_grid over the
certified seeds (n reported); mean g over all 20 seeds (primary) and over the certified seeds (secondary); mean
B/M of the grid comparator; the number of seeds where B and the stored test_shots choose different grid M.
Per task and variant: Spearman rank correlations over the h values of rho(D, g), rho(C_match, g), rho(C_grid, g)
(primary and secondary g) and rho(D, C_match); variant `relabel` drops an h with fewer than five certified seeds.
Real tasks (no mixture): C_match and C_grid per seed from the stored S7 fields; C_match needs the exact coverage at
floor(B), which no stored field has, so it is computed from the dump probabilities with the project's exact function.

Usage:  python scripts/20_analysis/cc_s17_frontier_gap.py --tag q12_ts [--workers 6] [--checks-only]
Refuses to overwrite its output. CPU only (numpy / scipy), one BLAS thread per process. The worker pool only splits
the independent (seed, h) cells; the numbers do not depend on the worker count.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import datetime as _dt
import hashlib
import json
import math
import platform
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_e2_heterogeneity as E2                       # noqa: E402  (frozen)
import cc_e2r_perseed as E2R                           # noqa: E402
import cc_ladder_dp as DP                              # noqa: E402
import cc_s7_cost_diagnostics as S7                    # noqa: E402
from cc_s6_early_deferral import t_interval            # noqa: E402  (frozen)

PLAN = "docs/03_protocols/06_audit_response_plan_v13.md sections 2.1 to 2.5 (S17)"
AUDIT = "docs/05_review/20_fable_audit_plan_v13.md"
TAGS = ("q12_ts", "sb_ts")
VARIANTS = ("orig", "relabel")
H_GRID = [0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]
SEEDS = list(range(20))
GRID_MS = list(E2.FIXED_MS)
RHO_THRESHOLD = 0.7
MIN_CERT_RELABEL = 5
TOL = 1e-12
FROZEN_EXPECTED = {
    "cc_s6_early_deferral.py": "d958406464197615c8f77141f71e658b19873613a9bfab9ea0263ac7e3c31cf9",
    "cc_e2_heterogeneity.py": "c40f9c43e749b36525f32aa593e4385b62bb9aad13acdcd969248015eff8e165",
    "cc_risk_control.py": "dd60b3edf6f87504b3742ff070f50647907bee3f153b1c33c3b603058d40789a",
    "cc_a2_real_task_gain.py": "9fc65e300aba5c749bbf4e4b743135e6d990a11573b72126365eea93f8b3dd06",
}
PLAN_MODULES = ("cc_s7_cost_diagnostics.py", "cc_e2r_perseed.py", "cc_ladder_dp.py", "cc_e2_heterogeneity.py",
                "cc_risk_control.py", "cc_s6_early_deferral.py", "cc_a2_real_task_gain.py")


# ------------------------------------------------------------------------------------- hashes
def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_state() -> dict:
    out = {}
    for name, exp in FROZEN_EXPECTED.items():
        got = sha256_file(HERE / name)
        out[name] = {"sha256": got, "expected_D21": exp, "match": bool(got == exp)}
    return out


def module_hashes() -> dict:
    names = set(PLAN_MODULES) | {Path(__file__).name}
    imported = set()
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve().parent == HERE:
            imported.add(Path(f).name)
    names |= imported
    return {"sha256": {n: sha256_file(HERE / n) for n in sorted(names) if (HERE / n).exists()},
            "imported_project_modules": sorted(imported)}


# ------------------------------------------------------------------------------------- definitions
def largest_grid_M(shots):
    """Largest grid M <= shots, or None when no grid M is <= shots (the g definition's empty set)."""
    ok = [M for M in GRID_MS if M <= shots]
    return max(ok) if ok else None


def d_index(K, b: float) -> tuple:
    """(Phi(b), mean(K >= 1/b), D = Phi(b) - mean(K >= 1/b)) for the empirical distribution of K."""
    K = np.asarray(K, dtype=float)
    phi = float(S7.knapsack_phi(K, b))
    tail = float(np.mean(K >= 1.0 / b))
    return phi, tail, phi - tail


def rebuild_mixture(d, h: float, seed: int) -> dict:
    """{split: (p, hard_mask)} from default_rng(50000 + seed) in the order dev, cal, test (E2R.mix_checked)."""
    rmix = np.random.default_rng(E2R.MIX_STREAM + int(seed))
    out = {}
    for name in ("dev", "cal", "test"):
        out[name] = E2R.mix_checked(np.asarray(d[f"p_exact_{name}"]), h, rmix, E2R.DEFAULT_T_EASY,
                                    E2R.DEFAULT_T_HARD)
    return out


def test_margin(pt) -> float:
    s = np.sort(pt, axis=1)
    return float((s[:, -1] - s[:, -2]).mean())


def replay_ladder(pt, seed: int, lam: float, dshot: float) -> dict:
    """Plan 2.2 (c): test shot stream default_rng(2000 + seed), ladder at the stored (lambda, dshot)."""
    traj = E2.ladder_sim(pt, np.random.default_rng(2000 + int(seed)))
    ac, _pr, sh = E2.ladder_decide(traj, lam, dshot)
    return {"test_cov": float(ac.mean()), "test_shots": float(sh.mean())}


def cell_stats(p1, lam: float, dshot: float, test_shots: float, memo: dict | None = None) -> dict:
    """D, C_match and C_grid of one (variant, h, seed) cell (plan 2.3)."""
    key = (float(lam), float(dshot))
    if memo is not None and key in memo:
        rec, K, cov_match = memo[key]
    else:
        rec = S7.analyse_seed(p1, lam, dshot)
        K, _above = S7.info_gap(p1, lam)
        cov_match = None
    B = float(rec["d_shots"]["B_expected_shots"])
    M_match = int(math.floor(B))
    if cov_match is None:
        cov_match = float(DP.fixed_accept_prob(p1, M_match, lam, dshot).mean())
        if memo is not None:
            memo[key] = (rec, K, cov_match)
    Lam = math.log(1.0 / dshot)
    b = B / Lam
    phi, tail, D = d_index(K, b)
    phi_diff = abs(phi - float(rec["c_F1_phi"]["asymptotic_baseline_Phi_B_over_Lambda"]))
    cov_lad = float(rec["b_U"]["ladder_E"]["cov_exact"])
    m_grid, m_grid_B = largest_grid_M(test_shots), largest_grid_M(B)
    cov_grid = float(rec["b_U"][f"fixed_M{m_grid}"]["cov_exact"]) if m_grid is not None else 0.0
    return {"lambda": float(lam), "dshot": float(dshot), "Lambda": Lam, "B": B, "b": b,
            "C_star": float(rec["C_star"]), "Phi_b": phi, "tail_K_ge_inv_b": tail, "D": D,
            "cov_ladder_exact": cov_lad, "M_match": M_match, "cov_fixed_match": cov_match,
            "C_match": cov_lad - cov_match,
            "test_shots_stored": float(test_shots), "M_grid": m_grid, "M_grid_from_B": m_grid_B,
            "grid_M_differs": bool(m_grid != m_grid_B), "cov_fixed_grid": cov_grid, "C_grid": cov_lad - cov_grid,
            "B_over_M_grid": (B / m_grid) if m_grid is not None else None, "phi_diff": phi_diff}


# ------------------------------------------------------------------------------------- worker tasks
def check_task(t: dict) -> dict:
    """Phase 1: mixture rebuild and the quantities of checks (a), (b), (c). No D, C or rho."""
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    mix = rebuild_mixture(d, t["h"], seed)
    pt = mix["test"][0]
    out = {"seed": seed, "h": t["h"], "shares": {k: float(v[1].mean()) for k, v in mix.items()},
           "margin": test_margin(pt), "replay": {}}
    for v, lad in t["ladders"].items():
        out["replay"][v] = None if lad is None else replay_ladder(pt, seed, lad["lambda"], lad["dshot"])
    return out


def compute_task(t: dict) -> dict:
    """Phase 2: D, C_match, C_grid of every certified variant at one (seed, h)."""
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    p1 = rebuild_mixture(d, t["h"], seed)["test"][0][:, 1]
    memo, out = {}, {}
    for v, lad in t["ladders"].items():
        out[v] = None if lad is None else cell_stats(p1, lad["lambda"], lad["dshot"], lad["test_shots"], memo)
    return out


def run_tasks(fn, tasks: list, workers: int, label: str, log) -> dict:
    """Run fn over tasks (inline when workers <= 1); results keyed by (str(h), seed)."""
    res, t0 = {}, time.time()
    step = max(1, len(tasks) // 7)
    if workers <= 1:
        for i, t in enumerate(tasks, 1):
            res[(str(t["h"]), t["seed"])] = fn(t)
            if i % step == 0 or i == len(tasks):
                log(f"  {label}: {i}/{len(tasks)} cells ({time.time() - t0:.0f}s)")
        return res
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        futs = {ex.submit(fn, t): t for t in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            res[(str(t["h"]), t["seed"])] = f.result()
            if i % step == 0 or i == len(tasks):
                log(f"  {label}: {i}/{len(tasks)} cells ({time.time() - t0:.0f}s)")
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return res


# ------------------------------------------------------------------------------------- statistics
def summ(x) -> dict:
    x = np.asarray(list(x), dtype=float)
    if len(x) == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95_t": None, "df": None}
    ti = t_interval(x)
    return {"n": int(len(x)), "mean": ti["mean"], "sd": ti["sd"], "ci95_t": ti["ci95_t"], "df": ti["df"]}


def spearman(x, y):
    """Spearman rank correlation (Pearson correlation of average ranks); None if undefined (n < 3 or a constant)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = rankdata(x), rankdata(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return None
    r = float(np.corrcoef(rx, ry)[0, 1])
    return None if r != r else r


def h_cell(h: float, rows: list) -> dict:
    """Per-h summary of one variant: rows = per-seed records (certified ones carry the cell values)."""
    cert = [r for r in rows if r["certified"]]
    gs_all = [r["g"] for r in rows]
    gs_cert = [r["g"] for r in cert]
    ms = [r["M_grid"] for r in cert]
    counts = {str(M): int(sum(1 for m in ms if m == M)) for M in GRID_MS}
    counts["none"] = int(sum(1 for m in ms if m is None))
    ratios = [r["B_over_M_grid"] for r in cert if r["B_over_M_grid"] is not None]
    return {"h": h, "n_seeds": len(rows), "n_certified": len(cert),
            "certified_seeds": [r["seed"] for r in cert],
            "uncertified_seeds": [r["seed"] for r in rows if not r["certified"]],
            "D": summ(r["D"] for r in cert), "C_match": summ(r["C_match"] for r in cert),
            "C_grid": summ(r["C_grid"] for r in cert),
            "mean_B": float(np.mean([r["B"] for r in cert])) if cert else None,
            "mean_test_shots_stored": float(np.mean([r["test_shots_stored"] for r in cert])) if cert else None,
            "mean_B_over_M_grid": float(np.mean(ratios)) if ratios else None,
            "n_seeds_B_over_M_grid": len(ratios),
            "n_seeds_grid_M_differs_B_vs_test_shots": int(sum(r["grid_M_differs"] for r in cert)),
            "grid_M_counts_by_test_shots": counts,
            "g_primary_mean_all_seeds": float(np.mean(gs_all)), "g_primary_n": len(gs_all),
            "g_secondary_mean_certified_seeds": float(np.mean(gs_cert)) if gs_cert else None,
            "g_secondary_n": len(gs_cert)}


def rank_correlations(cells: list, min_certified) -> dict:
    """Spearman over the h means. min_certified None: no h is dropped (all must have a certified seed)."""
    if min_certified is None:
        bad = [c["h"] for c in cells if c["n_certified"] < 1]
        if bad:
            raise SystemExit(f"STOP: no certified seed at h={bad}; the plan has no rule for variant orig")
        used, dropped = list(cells), []
    else:
        used = [c for c in cells if c["n_certified"] >= min_certified]
        dropped = [c["h"] for c in cells if c["n_certified"] < min_certified]
    D = [c["D"]["mean"] for c in used]
    Cm = [c["C_match"]["mean"] for c in used]
    Cg = [c["C_grid"]["mean"] for c in used]
    out = {"h_used": [c["h"] for c in used], "h_dropped_fewer_than_5_certified": dropped, "n_h": len(used)}
    for gname, gkey in (("primary_g", "g_primary_mean_all_seeds"), ("secondary_g", "g_secondary_mean_certified_seeds")):
        g = [c[gkey] for c in used]
        out[gname] = {"rho_D_g": spearman(D, g), "rho_C_match_g": spearman(Cm, g), "rho_C_grid_g": spearman(Cg, g)}
    out["rho_D_C_match"] = spearman(D, Cm)
    return out


# ------------------------------------------------------------------------------------- real tasks
def real_task_block(tag: str, s7_rows: list, dumps: dict) -> dict:
    """Per-seed C_match and C_grid of the real task from the stored S7 fields (plan 2.2, 2.4)."""
    rows, max_replay_diff = [], 0.0
    for r in s7_rows:
        s = int(r["seed"])
        d = np.load(dumps[s])
        if int(d["seed"]) != s:
            raise SystemExit(f"dump seed {int(d['seed'])} differs from S7 seed {s}")
        p1 = np.asarray(d["p_exact_test"])[:, 1]
        lam, dsh = float(r["lambda"]), float(r["dshot"])
        B = float(r["d_shots"]["B_expected_shots"])
        cov_lad = float(r["b_U"]["ladder_E"]["cov_exact"])
        shots = float(r["a2_ladder_test_shots_one_draw"])
        M_match = int(math.floor(B))
        cov_match = float(DP.fixed_accept_prob(p1, M_match, lam, dsh).mean())
        m_grid, m_grid_B = largest_grid_M(shots), largest_grid_M(B)
        if m_grid is not None:
            stored = float(r["b_U"][f"fixed_M{m_grid}"]["cov_exact"])
            again = float(DP.fixed_accept_prob(p1, m_grid, lam, dsh).mean())
            max_replay_diff = max(max_replay_diff, abs(again - stored))
            cov_grid = stored
        else:
            cov_grid = 0.0
        rows.append({"seed": s, "lambda": lam, "dshot": dsh, "B": B, "cov_ladder_exact": cov_lad,
                     "M_match": M_match, "cov_fixed_match": cov_match, "C_match": cov_lad - cov_match,
                     "test_shots_stored": shots, "M_grid": m_grid, "M_grid_from_B": m_grid_B,
                     "grid_M_differs": bool(m_grid != m_grid_B), "cov_fixed_grid": cov_grid,
                     "C_grid": cov_lad - cov_grid,
                     "B_over_M_grid": (B / m_grid) if m_grid is not None else None})
    if max_replay_diff > TOL:
        raise SystemExit(f"REGRESSION FAILED real task {tag}: recomputed fixed-read coverage differs from the stored "
                         f"S7 cov_exact by {max_replay_diff:.3e}")
    ratios = [r["B_over_M_grid"] for r in rows if r["B_over_M_grid"] is not None]
    counts = {str(M): int(sum(1 for r in rows if r["M_grid"] == M)) for M in GRID_MS}
    counts["none"] = int(sum(1 for r in rows if r["M_grid"] is None))
    return {"source": "stored cc_s7_cost_diagnostics_<tag>.json per_seed (lambda, dshot, b_U, d_shots, "
                      "a2_ladder_test_shots_one_draw)",
            "C_grid_from": "stored b_U.ladder_E.cov_exact minus stored b_U.fixed_M<M>.cov_exact, M = largest grid M <= "
                           "the stored one-draw test shots",
            "C_match_from": "no stored field holds the coverage of the M = floor(B) fixed read; computed from the dump "
                            "probabilities with DP.fixed_accept_prob(p_test, floor(B), lambda, dshot) and subtracted "
                            "from the stored ladder cov_exact",
            "fixed_replay_max_abs_diff_vs_stored_cov_exact": max_replay_diff,
            "n_seeds": len(rows), "C_match": summ(r["C_match"] for r in rows), "C_grid": summ(r["C_grid"] for r in rows),
            "mean_B": float(np.mean([r["B"] for r in rows])) if rows else None,
            "mean_B_over_M_grid": float(np.mean(ratios)) if ratios else None,
            "n_seeds_grid_M_differs_B_vs_test_shots": int(sum(r["grid_M_differs"] for r in rows)),
            "grid_M_counts_by_test_shots": counts, "per_seed": rows}


# ------------------------------------------------------------------------------------- driver
def seed_files(instances: Path, tag: str) -> dict:
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    out = {}
    for f in instances.glob(f"cc_{tag}_seed*.npz"):
        mm = pat.match(f.name)
        if mm:
            out[int(mm.group(1))] = f
    return out


def load_stored(rd: Path, tag: str):
    e2r_path = rd / f"cc_e2r_perseed_{tag}.json"
    s7_path = rd / f"cc_s7_cost_diagnostics_{tag}.json"
    for p in (e2r_path, s7_path):
        if not p.exists():
            raise SystemExit(f"REFUSED: stored input {p} is missing")
    e2r = json.loads(e2r_path.read_text(encoding="utf-8"))
    s7 = json.loads(s7_path.read_text(encoding="utf-8"))
    cfg = e2r["config"]
    if (list(cfg["h"]) != H_GRID or list(cfg["seeds"]) != SEEDS or list(cfg["variants"]) != list(VARIANTS)
            or cfg["t_easy"] != E2R.DEFAULT_T_EASY or cfg["t_hard"] != E2R.DEFAULT_T_HARD
            or cfg["fixed_Ms"] != GRID_MS):
        raise SystemExit("REFUSED: stored e2r configuration differs from the S17 plan (h grid, seeds, variants, "
                         "temperatures or fixed budgets)")
    return e2r_path, e2r, s7_path, s7


def check_regression(e2r: dict, ph1: dict) -> dict:
    """Checks (a), (b), (c) of plan 2.2 and the per_h mean_g identity. Returns the record; raises on failure."""
    bad = []
    stored_share = {(int(c["seed"]), float(c["h"]), c["split"]): float(c["share"]) for c in e2r["mixture_checks"]}
    n_a, max_a = 0, 0.0
    for (hs, s), r in ph1.items():
        for split, share in r["shares"].items():
            key = (s, float(hs), split)
            if key not in stored_share:
                bad.append(f"(a) no stored mixture_checks entry for {key}")
                continue
            dif = abs(share - stored_share[key])
            n_a += 1
            max_a = max(max_a, dif)
            if dif > TOL:
                bad.append(f"(a) share seed {s} h {hs} {split}: rebuilt {share} stored {stored_share[key]}")
    if len(stored_share) != len(SEEDS) * len(H_GRID) * 3:
        bad.append(f"(a) stored mixture_checks has {len(stored_share)} entries, expected {len(SEEDS) * len(H_GRID) * 3}")
    n_b, max_b = 0, 0.0
    for h in H_GRID:
        hs = str(h)
        mean_margin = float(np.mean([ph1[(hs, s)]["margin"] for s in SEEDS]))
        for v in VARIANTS:
            st = float(e2r["per_h"][v][hs]["old_aggregate"]["mean_margin"])
            dif = abs(mean_margin - st)
            n_b += 1
            max_b = max(max_b, dif)
            if dif > TOL:
                bad.append(f"(b) mean margin h {hs} {v}: rebuilt {mean_margin} stored {st}")
    n_c, max_c_cov, max_c_sh = 0, 0.0, 0.0
    for v in VARIANTS:
        for h in H_GRID:
            hs = str(h)
            for r in e2r["per_seed"][v][hs]:
                lad = r["ladder"]
                if not lad["certified"]:
                    continue
                rp = ph1[(hs, int(r["seed"]))]["replay"][v]
                d1, d2 = abs(rp["test_cov"] - float(lad["test_cov"])), abs(rp["test_shots"] - float(lad["test_shots"]))
                n_c += 1
                max_c_cov, max_c_sh = max(max_c_cov, d1), max(max_c_sh, d2)
                if d1 > TOL or d2 > TOL:
                    bad.append(f"(c) ladder replay {v} h {hs} seed {r['seed']}: test_cov {rp['test_cov']} vs "
                               f"{lad['test_cov']}, test_shots {rp['test_shots']} vs {lad['test_shots']}")
    n_g, max_g = 0, 0.0
    for v in VARIANTS:
        for h in H_GRID:
            hs = str(h)
            rows = e2r["per_seed"][v][hs]
            if [int(r["seed"]) for r in rows] != SEEDS:
                bad.append(f"g identity: seed order of {v} h {hs} differs from 0..19")
                continue
            dif = abs(float(np.mean([r["g"] for r in rows])) - float(e2r["per_h"][v][hs]["mean_g"]))
            n_g += 1
            max_g = max(max_g, dif)
            if dif > TOL:
                bad.append(f"g identity {v} h {hs}: mean of per-seed g differs from per_h mean_g by {dif:.3e}")
            if sum(bool(r["ladder"]["certified"]) for r in rows) != int(e2r["per_h"][v][hs]["n_ladder_certified"]):
                bad.append(f"certified count {v} h {hs} differs from per_h n_ladder_certified")
    if bad:
        raise SystemExit("REGRESSION FAILED (no output written): " + " | ".join(bad[:8])
                         + (f" | ... {len(bad)} failures in all" if len(bad) > 8 else ""))
    return {"a_share_equals_stored_mixture_checks": {"n_compared": n_a, "max_abs_diff": max_a, "tolerance": TOL,
                                                     "pass": True},
            "b_mean_margin_equals_stored_old_aggregate": {"n_compared": n_b, "max_abs_diff": max_b, "tolerance": TOL,
                                                          "compared_with": "per_h.orig and per_h.relabel", "pass": True},
            "c_ladder_replay_equals_stored_test_cov_and_test_shots": {
                "n_cells": n_c, "max_abs_diff_test_cov": max_c_cov, "max_abs_diff_test_shots": max_c_sh,
                "tolerance": TOL, "pass": True},
            "g_mean_equals_stored_per_h_mean_g": {"n_compared": n_g, "max_abs_diff": max_g, "tolerance": TOL,
                                                  "pass": True}}


def build_parser():
    ap = argparse.ArgumentParser(description="S17: plug-in limiting gap D, coverage gaps C and the five-budget gain g")
    ap.add_argument("--tag", required=True, choices=TAGS)
    ap.add_argument("--results-dir", default=str(RESULTS), help="stored e2r / S7 results and results/instances")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=6, help="processes over the independent (seed, h) cells")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks (a), (b), (c) only; no D, C or rho is computed, no output is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    out_path = od / f"cc_s17_frontier_gap_{tag}.json"
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    fz0 = frozen_state()
    if not all(v["match"] for v in fz0.values()):
        raise SystemExit("REFUSED: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz0.items() if not v["match"]))
    dumps = seed_files(rd / "instances", tag)
    if sorted(dumps) != SEEDS:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {SEEDS}")
    e2r_path, e2r, s7_path, s7 = load_stored(rd, tag)
    if sorted(int(r["seed"]) for r in s7["per_seed"]) != [s for s in SEEDS
                                                          if s not in s7["config"]["skipped_seeds_ladder_not_certified"]]:
        raise SystemExit("REFUSED: S7 seeds differ from the plan (seeds 0..19 minus the skipped ones)")

    def log(msg):
        print(msg, flush=True)

    log(f"S17 [{tag}] variants {list(VARIANTS)}, h {H_GRID}, seeds 0..19 | workers={a.workers} "
        f"threads/process={os.environ.get('OMP_NUM_THREADS')} | {'CHECKS ONLY' if a.checks_only else 'full run'}")
    t0 = time.time()
    tasks = []
    for h in H_GRID:
        for s in SEEDS:
            lad = {}
            for v in VARIANTS:
                rec = e2r["per_seed"][v][str(h)][s]
                if int(rec["seed"]) != s:
                    raise SystemExit(f"stored seed order differs at {v} h {h} index {s}")
                L = rec["ladder"]
                lad[v] = ({"lambda": float(L["lambda"]), "dshot": float(L["dshot"]),
                           "test_shots": float(L["test_shots"])} if L["certified"] else None)
            tasks.append({"tag": tag, "h": h, "seed": s, "dump": str(dumps[s]), "ladders": lad})
    log("phase 1: mixture rebuild and regression checks (a), (b), (c)")
    ph1 = run_tasks(check_task, tasks, a.workers, "phase 1", log)
    regression = check_regression(e2r, ph1)
    t_phase1 = round(time.time() - t0, 1)
    for k, v in regression.items():
        log(f"  PASS {k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "pass"))
    if a.checks_only:
        log(f"checks only: all regression checks pass ({t_phase1}s); no output written")
        return None
    log("phase 2: D, C_match, C_grid")
    t1 = time.time()
    ph2 = run_tasks(compute_task, tasks, a.workers, "phase 2", log)
    t_phase2 = round(time.time() - t1, 1)

    per_seed, per_h, ranks = {v: {} for v in VARIANTS}, {v: {} for v in VARIANTS}, {}
    phi_diff = 0.0
    for v in VARIANTS:
        cells = []
        for h in H_GRID:
            hs = str(h)
            rows = []
            for rec in e2r["per_seed"][v][hs]:
                s = int(rec["seed"])
                row = {"seed": s, "certified": bool(rec["ladder"]["certified"]), "g": float(rec["g"])}
                cs = ph2[(hs, s)][v]
                if row["certified"]:
                    row.update(cs)
                    phi_diff = max(phi_diff, cs["phi_diff"])
                rows.append(row)
            per_seed[v][hs] = rows
            per_h[v][hs] = h_cell(h, rows)
            cells.append(per_h[v][hs])
        ranks[v] = rank_correlations(cells, MIN_CERT_RELABEL if v == "relabel" else None)
    if phi_diff > TOL:
        raise SystemExit(f"REGRESSION FAILED: Phi(b) differs from S7's asymptotic baseline by {phi_diff:.3e}")
    regression["phi_b_equals_S7_asymptotic_baseline"] = {"max_abs_diff": phi_diff, "tolerance": TOL, "pass": True}
    rho_dg = ranks["orig"]["primary_g"]["rho_D_g"]
    reading_input = {"variant": "orig", "rho_D_g_primary": rho_dg, "threshold": RHO_THRESHOLD,
                     "meets_threshold": bool(rho_dg is not None and rho_dg >= RHO_THRESHOLD)}
    real = real_task_block(tag, s7["per_seed"], dumps)
    regression["real_task_fixed_read_replay_equals_stored_S7_cov_exact"] = {
        "max_abs_diff": real["fixed_replay_max_abs_diff_vs_stored_cov_exact"], "tolerance": TOL, "pass": True}

    fz1 = frozen_state()
    if not all(v["match"] for v in fz1.values()):
        raise SystemExit("ABORT (no output written): a frozen file changed during the run: "
                         + ", ".join(k for k, v in fz1.items() if not v["match"]))
    regression["frozen_files_sha256"] = {"before": fz0, "after": fz1,
                                         "all_equal_D21_before_and_after": bool(
                                             all(v["match"] for v in fz0.values()) and all(v["match"] for v in fz1.values()))}
    out = {"config": {"tag": tag, "plan": PLAN, "audit": AUDIT, "variants": list(VARIANTS), "h": H_GRID,
                      "seeds": SEEDS, "grid_Ms": GRID_MS, "rho_threshold": RHO_THRESHOLD,
                      "relabel_min_certified_seeds_per_h": MIN_CERT_RELABEL,
                      "definitions": {
                          "B": "d_shots.B_expected_shots of cc_s7_cost_diagnostics.analyse_seed (expected shots)",
                          "b": "B / Lambda, Lambda = ln(1/dshot)",
                          "K": "cc_s7_cost_diagnostics.info_gap(p_test, lambda) at the ladder's deployed (lambda, dshot)",
                          "D": "Phi(b) - mean(K >= 1/b); plug-in value of the limiting gap of Proposition 3, not a bound",
                          "C_match": "exact ladder coverage - exact coverage of the M = floor(B) fixed read, same "
                                     "(lambda, dshot); primary",
                          "C_grid": "exact ladder coverage - exact coverage of the fixed read at the largest grid M "
                                    "<= stored test_shots (0 if none), same (lambda, dshot); auxiliary",
                          "g": "stored per-seed gain of cc_e2r_perseed (no recomputation); primary = mean over all 20 "
                               "seeds, secondary = mean over the seeds with a certified ladder",
                          "stored_test_shots_role": "chooses the grid M only (equal to the comparison budget of g)"},
                      "interval": "two-sided 95% t interval over the certified seeds (cc_s6_early_deferral.t_interval)",
                      "rank_correlation": "Spearman over the h means (average ranks); values only, no test",
                      "streams": {"mixture": f"default_rng({E2R.MIX_STREAM} + seed), order dev, cal, test",
                                  "test_shots_replay": "default_rng(2000 + seed)"},
                      "workers": a.workers},
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}",
                          "created": _dt.datetime.now().isoformat(timespec="seconds"),
                          "command_line": [Path(sys.executable).name] + sys.argv,
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(),
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                          "modules": module_hashes(),
                          "e2r_file_sha256": {e2r_path.name: sha256_file(e2r_path)},
                          "s7_file_sha256": {s7_path.name: sha256_file(s7_path)},
                          "dumps_sha256": {dumps[s].name: sha256_file(dumps[s]) for s in SEEDS},
                          "elapsed_sec": round(time.time() - t0, 1), "elapsed_phase1_sec": t_phase1,
                          "elapsed_phase2_sec": t_phase2},
           "regression": regression, "reading_rule_input": reading_input,
           "rank_correlations": ranks, "per_h": per_h, "real_task": real, "per_seed": per_seed}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    od.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    for v in VARIANTS:
        r = ranks[v]
        log(f"  [{v}] rho(D,g)={r['primary_g']['rho_D_g']} rho(C_match,g)={r['primary_g']['rho_C_match_g']} "
            f"rho(C_grid,g)={r['primary_g']['rho_C_grid_g']} rho(D,C_match)={r['rho_D_C_match']} "
            f"dropped h={r['h_dropped_fewer_than_5_certified']}")
    return out


if __name__ == "__main__":
    main()
