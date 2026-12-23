# -*- coding: utf-8 -*-
"""A1 - fixed-sequence testing over the E1 joint grid, with verification V1, V2a, V2b.

Pre-registered in docs/03_protocols/06_audit_response_plan_v03.md, section 4.1 (approved
2026-11-12). Theory: docs/01_narrative/02_theory_guarantees_v01.md, Proposition 1 and
remark 2 (LTT section 2.3.1, Algorithm 1 and Proposition 3, p.5).

Joint grid (identical to E1): 6 policies (fixed M in {64,...,1024} and the adaptive
ladder) x 20 lambda in [0.02, 0.60] x 3 delta_shot = 360 configurations.

  * 18 chains = (policy, delta_shot); 20 hypotheses per chain (one per lambda).
  * PRIMARY order (fixed a priori, plan step 3): lambda DESCENDING (0.60 -> 0.02) in every
    chain. Each chain is tested in that order at level delta/18 and stops at the first
    non-rejection. Certified set = union of the rejected prefixes. Bonferroni across
    chains. No step-up inside a chain.
  * Auxiliary analyses (always reported, no adoption role): (a) Bonferroni delta/360,
    which is exactly the E1 procedure; (b) dev-ordered chains (dev p-values ascending at
    the same alpha; dev shots from a fresh np.random.default_rng(3000+seed) per policy;
    ties by dev coverage descending, then lambda ascending).

The testing step is ONE pure function, `fixed_sequence_reject`, used by the main analysis,
V1 (chains of length 1 at delta/360), V2a and V2b. Comparisons are inclusive (p <= level),
so p = 0 is always rejected.

Random streams (plan section 1): calibration shots 1000+seed, test shots 2000+seed,
dev order shots 3000+seed, V2b population shots 7000+seed, V2a synthetic 8000. A fresh
generator is created per policy, exactly as E1 does. The V2b resampling stream (indices
drawn from the pool) is not named in the plan; it is np.random.default_rng([7000+seed, 1])
and is shared by every procedure and scenario of that (dataset, seed).

CLI:
  --mode v1    : chains of one configuration at delta/360 must reproduce
                 results/cc_e1_joint_grid_<tag>.json exactly (no file written, log only)
  --mode v2a   : synthetic exact-level test -> results/cc_a1_fwer_synthetic.json
  --mode main  : A1 analysis for --tag      -> results/cc_a1_fixed_sequence_<tag>.json
  --mode v2b   : dump-based FWER Monte Carlo (datasets q12 and sb)
                                            -> results/cc_a1_fwer_mc.json
  --mode all   : v1, v2a, main, v2b in that order
Outputs are never overwritten: the script stops if a target file already exists.
Console output is appended (never truncated) to results/log_a1_fixed_sequence.txt.

CPU only - no torch / pennylane imports.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import beta as _beta, binom

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from cc_risk_control import (cp_bounds, margin_interval, LAMBDA_GRID, DSHOT_GRID,  # noqa: E402,F401
                             DELTA_FWER, STAGES, INCR, MMAX)
from cc_e1_joint_grid import (fixed_sim, fixed_decide, ladder_sim, ladder_decide,  # noqa: E402
                              FIXED_MS, BUDGETS)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
LOG_PATH = RESULTS / "log_a1_fixed_sequence.txt"

POLICIES = [f"M{M}" for M in FIXED_MS] + ["ladder"]
N_LAM = len(LAMBDA_GRID)                       # 20
N_DSH = len(DSHOT_GRID)                        # 3
N_CHAINS = len(POLICIES) * N_DSH               # 18
L_JOINT = N_CHAINS * N_LAM                     # 360
LEVEL_FS = DELTA_FWER / N_CHAINS               # delta/18 per chain
LEVEL_BONF = DELTA_FWER / L_JOINT              # delta/360 per configuration
CHAIN_LABELS = [f"{pol}|dshot={dsh}" for pol in POLICIES for dsh in DSHOT_GRID]

ALPHA_SCALE = 0.8
SEED_CAL, SEED_TEST, SEED_DEV, SEED_POP, SEED_SYN = 1000, 2000, 3000, 7000, 8000

# V2a / V2b constants (plan 4.1)
V2A_R = 20_000
V2A_FALSE_PER_CHAIN = 5
V2B_R = 2_000
V2B_SEEDS = [0, 1, 2]
V2B_FALLBACK_SEEDS = [3, 4]
V2B_TAGS = ["q12", "sb"]
V2B_N_COMBOS = 36                              # 2 datasets x 3 seeds x 2 scenarios x 3 procedures
V2B_CONF_ALPHA = 0.05 / V2B_N_COMBOS           # one-sided CP lower bound at 1 - 0.05/36
V2B_FWER_BOUND = 0.10
V2B_POWER_ALPHA = 0.05                         # NC1 one-sided 95% CP lower bound


# ---------------------------------------------------------------------------------------
# Pure testing step
# ---------------------------------------------------------------------------------------
def fixed_sequence_reject(pvals, order, level):
    """Fixed-sequence testing inside each chain (LTT Algorithm 1), PURE function.

    pvals : array [..., C, H] of p-values (any leading batch dims).
    order : int array broadcastable to pvals; along the last axis, a permutation of 0..H-1
            listing hypothesis indices in testing order (order[..., c, 0] is tested first).
    level : per-chain level. A hypothesis is rejected iff it and every hypothesis before it
            in its chain's order satisfy p <= level (inclusive, so p = 0 is always rejected;
            NaN never rejects). Testing stops at the first non-rejection.
    Returns a bool array shaped like pvals, indexed by the ORIGINAL hypothesis positions:
    the certified set is the union over chains of the rejected prefixes.
    """
    p = np.asarray(pvals, dtype=float)
    o = np.broadcast_to(np.asarray(order), p.shape)
    if not np.issubdtype(o.dtype, np.integer):
        raise TypeError("order must be an integer array")
    H = p.shape[-1]
    if not np.array_equal(np.sort(o, axis=-1), np.broadcast_to(np.arange(H), p.shape)):
        raise ValueError("order must be a permutation of 0..H-1 along the last axis")
    p_ord = np.take_along_axis(p, o, axis=-1)
    rej_ord = np.logical_and.accumulate(p_ord <= level, axis=-1)
    out = np.zeros(p.shape, dtype=bool)
    np.put_along_axis(out, o, rej_ord, axis=-1)
    return out


def single_config_reject(pvals, level):
    """Each configuration is its own chain of length 1 (Bonferroni when level = delta/L).

    Uses the same pure function: [..., C, H] -> [..., C*H, 1] with the trivial order.
    """
    p = np.asarray(pvals, dtype=float)
    flat = p.reshape(p.shape[:-2] + (p.shape[-2] * p.shape[-1], 1))
    rej = fixed_sequence_reject(flat, np.zeros(flat.shape, dtype=np.int64), level)
    return rej.reshape(p.shape)


# ---------------------------------------------------------------------------------------
# Orders (V3: primary depends only on lambda, dev order only on dev arrays)
# ---------------------------------------------------------------------------------------
def primary_order(lambdas, n_chains=N_CHAINS):
    """Lambda descending in every chain. Depends ONLY on the lambda values."""
    lam = np.asarray(lambdas, dtype=float)
    one = np.argsort(-lam, kind="stable").astype(np.int64)
    return np.tile(one, (n_chains, 1))


def dev_order(dev_p, dev_cov, lambdas):
    """Auxiliary order: dev p ascending, ties by dev coverage descending, then lambda ascending.

    Receives ONLY dev-derived arrays (dev_p, dev_cov: [C, H]) and the lambda values.
    """
    dp = np.asarray(dev_p, dtype=float)
    dc = np.asarray(dev_cov, dtype=float)
    lam = np.asarray(lambdas, dtype=float)
    out = np.empty(dp.shape, dtype=np.int64)
    for c in range(dp.shape[0]):
        out[c] = np.lexsort((lam, -dc[c], dp[c]))       # last key is primary
    return out


# ---------------------------------------------------------------------------------------
# Grid decisions and p-values (identical calls to E1)
# ---------------------------------------------------------------------------------------
def config_decisions(p_exact, y, seed_base, seed):
    """Acceptance, error and cost for all 360 configurations, chain layout [18, 20, n].

    Shots: a FRESH np.random.default_rng(seed_base + seed) per policy (as E1 does for
    calibration with seed_base=1000). Chain c = policy_index * 3 + dshot_index, hypothesis
    h = lambda index (ascending LAMBDA_GRID). cost = M for fixed M, mean ladder shots.
    """
    y = np.asarray(y).astype(int)
    n = len(y)
    acc = np.zeros((N_CHAINS, N_LAM, n), dtype=bool)
    err = np.zeros((N_CHAINS, N_LAM, n), dtype=bool)
    cost = np.zeros((N_CHAINS, N_LAM))
    for pi, M in enumerate(FIXED_MS):
        rng = np.random.default_rng(seed_base + seed)
        k = fixed_sim(p_exact, M, rng)
        for j, dsh in enumerate(DSHOT_GRID):
            c = pi * N_DSH + j
            for h, lam in enumerate(LAMBDA_GRID):
                a, pred = fixed_decide(k, M, lam, dsh)
                acc[c, h] = a
                err[c, h] = a & (pred != y)
                cost[c, h] = float(M)
    rng = np.random.default_rng(seed_base + seed)
    traj = ladder_sim(p_exact, rng)
    pi = len(FIXED_MS)
    for j, dsh in enumerate(DSHOT_GRID):
        c = pi * N_DSH + j
        for h, lam in enumerate(LAMBDA_GRID):
            a, pred, sh = ladder_decide(traj, lam, dsh)
            acc[c, h] = a
            err[c, h] = a & (pred != y)
            cost[c, h] = float(sh.mean())
    return acc, err, cost


def binom_pvalues(k, m, alpha):
    """P = F_Bin(k; m, alpha) for m >= 1, and 1 for m = 0 (Lemma 2)."""
    k = np.asarray(k)
    m = np.asarray(m)
    p = np.ones(np.broadcast(k, m).shape)
    pos = m > 0
    if np.any(pos):
        p[pos] = binom.cdf(np.broadcast_to(k, p.shape)[pos], np.broadcast_to(m, p.shape)[pos], alpha)
    return p


def alpha_from_dev(d, scale=ALPHA_SCALE):
    """alpha = scale x dev error rate of the exact classifier (E1 rule)."""
    yd = np.asarray(d["y_dev"]).astype(int)
    return scale * float((np.asarray(d["p_exact_dev"]).argmax(1) != yd).mean())


def compute_orders(d, seed, alpha):
    """Primary and dev orders for one seed. Reads ONLY d['p_exact_dev'] and d['y_dev']."""
    p_dev = np.asarray(d["p_exact_dev"])
    y_dev = np.asarray(d["y_dev"]).astype(int)
    acc, err, _ = config_decisions(p_dev, y_dev, SEED_DEV, seed)
    m = acc.sum(-1)
    k = err.sum(-1)
    dp = binom_pvalues(k, m, alpha)
    dc = m / len(y_dev)
    return primary_order(LAMBDA_GRID), dev_order(dp, dc, LAMBDA_GRID), dp, dc


# ---------------------------------------------------------------------------------------
# Selection and deployment (identical to E1)
# ---------------------------------------------------------------------------------------
def _cfg(c, h):
    pol = POLICIES[c // N_DSH]
    return pol, float(LAMBDA_GRID[h]), float(DSHOT_GRID[c % N_DSH])


def select_and_deploy(cert, m_cal, n_cal, cal_cost, p_test, y_test, seed, alpha):
    """E1 selection: per budget B, max calibration coverage among certified with cost <= B.

    Candidates are enumerated in E1's order (M64..M1024, ladder; dshot; lambda ascending),
    so ties resolve exactly as E1's max(). Test shots: fresh default_rng(2000 + seed).
    """
    yt = np.asarray(y_test).astype(int)
    certified = []
    for c in range(N_CHAINS):
        for h in range(N_LAM):
            if cert[c, h]:
                pol, lam, dsh = _cfg(c, h)
                certified.append((pol, lam, dsh, int(m_cal[c, h]) / n_cal, float(cal_cost[c, h])))
    by_budget = {}
    cache = {}
    for B in BUDGETS:
        cands = [c for c in certified if c[4] <= B + 1e-9]
        if not cands:
            by_budget[str(B)] = None
            continue
        pol, lam, dsh, ccov, ccost = max(cands, key=lambda c: c[3])
        key = (pol, lam, dsh)
        if key not in cache:
            rt = np.random.default_rng(SEED_TEST + seed)
            if pol == "ladder":
                acc, pred, sh = ladder_decide(ladder_sim(p_test, rt), lam, dsh)
                tcost = float(sh.mean())
            else:
                M = int(pol[1:])
                kt = fixed_sim(p_test, M, rt)
                acc, pred = fixed_decide(kt, M, lam, dsh)
                tcost = float(M)
            tcov = float(acc.mean())
            trisk = float((pred[acc] != yt[acc]).mean()) if acc.any() else float("nan")
            cache[key] = (tcov, trisk, tcost)
        tcov, trisk, tcost = cache[key]
        by_budget[str(B)] = {"policy": pol, "lambda": lam, "dshot": dsh,
                             "cal_cov": ccov, "cal_cost": ccost,
                             "test_cov": tcov, "test_risk": _nn(trisk),
                             "test_cost": tcost, "held": bool(trisk <= alpha)}
    return certified, by_budget


def _nn(x):
    return None if (isinstance(x, float) and math.isnan(x)) else x


def analyse_seed(d, alpha_scale=ALPHA_SCALE, procedures=("primary", "bonferroni", "dev_order")):
    """Run the requested procedures on one dump. Returns a JSON-ready dict."""
    seed = int(d["seed"])
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    alpha = alpha_from_dev(d, alpha_scale)
    acc, err, cost = config_decisions(np.asarray(d["p_exact_cal"]), yc, SEED_CAL, seed)
    m = acc.sum(-1)
    k = err.sum(-1)
    p = binom_pvalues(k, m, alpha)
    del acc, err

    orders = {}
    if "primary" in procedures or "dev_order" in procedures:
        o_pri, o_dev, dev_p, dev_cov = compute_orders(d, seed, alpha)
        orders = {"primary": o_pri, "dev_order": o_dev}

    row = {"seed": seed, "alpha": alpha, "n_cal": n_cal, "procedures": {}}
    for proc in procedures:
        if proc == "bonferroni":
            level = LEVEL_BONF
            cert = single_config_reject(p, level)
        else:
            level = LEVEL_FS
            cert = fixed_sequence_reject(p, orders[proc], level)
        certified, by_budget = select_and_deploy(cert, m, n_cal, cost, np.asarray(d["p_exact_test"]),
                                                 d["y_test"], seed, alpha)
        rec = {"level": level, "n_certified": len(certified),
               "certified_configs": [[c[0], c[1], c[2]] for c in certified],
               "by_budget": by_budget}
        if proc != "bonferroni":
            rec["chain_prefix_len"] = {CHAIN_LABELS[c]: int(cert[c].sum()) for c in range(N_CHAINS)}
        if proc == "dev_order":
            rec["order_lambda"] = {CHAIN_LABELS[c]: [float(LAMBDA_GRID[h]) for h in orders[proc][c]]
                                   for c in range(N_CHAINS)}
        row["procedures"][proc] = rec
    row["min_cal_p"] = float(p.min())
    return row


# ---------------------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------------------
class _Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def _refuse_existing(path: Path):
    if path.exists():
        raise SystemExit(f"REFUSED: output {path} already exists (results are never overwritten)")


def _dump_files(tag, n=20):
    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{tag}_seed*.npz")))[:n]
    if not files:
        raise SystemExit(f"no dumps found for tag={tag}")
    return files


def _load_seed(tag, seed):
    f = RESULTS / "instances" / f"cc_{tag}_seed{seed}.npz"
    if not f.exists():
        raise SystemExit(f"missing dump {f}")
    return np.load(f)


def _provenance():
    return {"script": "scripts/20_analysis/cc_a1_fixed_sequence.py",
            "plan": "docs/03_protocols/06_audit_response_plan_v03.md section 4.1",
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__}


def _write_json(path: Path, obj):
    _refuse_existing(path)
    path.write_text(json.dumps(obj, indent=2, default=float, allow_nan=False), encoding="utf-8")
    print(f"wrote {path}")


def _cp_lower(x, n, a):
    """One-sided Clopper-Pearson lower bound at confidence 1 - a."""
    return 0.0 if x == 0 else float(_beta.ppf(a, x, n - x + 1))


# ---------------------------------------------------------------------------------------
# V1: Bonferroni mode reproduces E1 exactly
# ---------------------------------------------------------------------------------------
def _e1_compare(row_bonf, e1_row):
    """Return a list of mismatch strings between our Bonferroni row and an E1 per_seed row."""
    bad = []
    if row_bonf["alpha"] != e1_row["alpha"]:
        bad.append(f"alpha {row_bonf['alpha']} vs {e1_row['alpha']}")
    proc = row_bonf["procedures"]["bonferroni"]
    if proc["n_certified"] != e1_row["certified"]:
        bad.append(f"certified {proc['n_certified']} vs {e1_row['certified']}")
    e1b = e1_row.get("by_budget", {})
    for B in BUDGETS:
        ours = proc["by_budget"].get(str(B)) if proc["n_certified"] else None
        theirs = e1b.get(str(B)) if e1b else None
        if (ours is None) != (theirs is None):
            bad.append(f"B={B}: presence {ours is not None} vs {theirs is not None}")
            continue
        if ours is None:
            continue
        for key in ("policy", "lambda", "dshot", "test_cov", "test_risk", "test_cost", "held"):
            a, b = ours[key], theirs[key]
            if isinstance(b, float) and math.isnan(b):
                b = None
            if a != b:
                bad.append(f"B={B} {key}: {a} vs {b}")
    return bad


def run_v1(tag):
    e1_path = RESULTS / f"cc_e1_joint_grid_{tag}.json"
    if not e1_path.exists():
        print(f"V1 skipped: {e1_path} does not exist")
        return None
    e1 = json.loads(e1_path.read_text(encoding="utf-8"))
    files = _dump_files(tag)
    print(f"V1 [{tag}] chains of ONE configuration at delta/360 = {LEVEL_BONF:.3e} vs {e1_path.name}")
    e1_rows = {r["seed"]: r for r in e1["per_seed"]}
    n_ok = 0
    all_bad = {}
    for f in files:
        d = np.load(f)
        row = analyse_seed(d, procedures=("bonferroni",))
        seed = row["seed"]
        bad = _e1_compare(row, e1_rows[seed]) if seed in e1_rows else ["seed missing in E1 JSON"]
        status = "OK" if not bad else "MISMATCH"
        n_ok += not bad
        print(f"  seed {seed:>2}: certified {row['procedures']['bonferroni']['n_certified']:>3}  {status}"
              + ("" if not bad else "  " + "; ".join(bad)))
        if bad:
            all_bad[seed] = bad
    ok = (n_ok == len(files)) and len(files) == len(e1["per_seed"])
    print(f"V1 [{tag}] {'PASS' if ok else 'FAIL'}: {n_ok}/{len(files)} seeds reproduce E1 exactly")
    return {"tag": tag, "pass": ok, "n_ok": n_ok, "n_seeds": len(files), "mismatches": all_bad}


# ---------------------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------------------
def _summarise(per_seed, proc, n_seeds):
    rows = [r["procedures"][proc] for r in per_seed]
    cert_counts = [r["n_certified"] for r in rows]
    out = {"certified_seeds": int(sum(c > 0 for c in cert_counts)), "n_seeds": n_seeds,
           "n_certified_per_seed": {str(r["seed"]): r["procedures"][proc]["n_certified"]
                                    for r in per_seed},
           "mean_n_certified": float(np.mean(cert_counts)), "by_budget": {}}
    for B in BUDGETS:
        sel = [r["by_budget"].get(str(B)) for r in rows if r["by_budget"].get(str(B))]
        cnt = {}
        for s in sel:
            cnt[s["policy"]] = cnt.get(s["policy"], 0) + 1
        risks = [s["test_risk"] for s in sel if s["test_risk"] is not None]
        out["by_budget"][str(B)] = {
            "deployed_seeds": len(sel), "selection_counts": cnt,
            "mean_test_cov": float(np.mean([s["test_cov"] for s in sel])) if sel else None,
            "mean_test_risk": float(np.mean(risks)) if risks else None,
            "mean_test_cost": float(np.mean([s["test_cost"] for s in sel])) if sel else None,
            "held": int(sum(s["held"] for s in sel))}
    return out


_PAIR = {"q12": "sb", "sb": "q12", "q12_par": "sb_par", "sb_par": "q12_par"}


def adoption_outcome(summary_a, summary_b):
    """Plan step 10: primary is the main procedure iff it certifies at least as many seeds
    as Bonferroni on BOTH datasets; otherwise Bonferroni stays the main procedure."""
    ok = all(s["primary"]["certified_seeds"] >= s["bonferroni"]["certified_seeds"]
             for s in (summary_a, summary_b))
    return "fixed_sequence_primary" if ok else "bonferroni"


def run_main(tag):
    out_path = RESULTS / f"cc_a1_fixed_sequence_{tag}.json"
    _refuse_existing(out_path)
    files = _dump_files(tag)
    print(f"A1 main [{tag}] {len(files)} seeds | primary: 18 chains, lambda descending, "
          f"level delta/18 = {LEVEL_FS:.3e} | Bonferroni delta/360 = {LEVEL_BONF:.3e} | "
          f"alpha = {ALPHA_SCALE} x dev error")
    per_seed = []
    for f in files:
        d = np.load(f)
        row = analyse_seed(d)
        per_seed.append(row)
        pr = row["procedures"]
        print(f"  seed {row['seed']:>2} alpha={row['alpha']:.4f}  certified: primary "
              f"{pr['primary']['n_certified']:>3}  bonferroni {pr['bonferroni']['n_certified']:>3}  "
              f"dev_order {pr['dev_order']['n_certified']:>3}  (min cal p {row['min_cal_p']:.3e})")

    summary = {proc: _summarise(per_seed, proc, len(files))
               for proc in ("primary", "bonferroni", "dev_order")}

    # V1 regression inside main: Bonferroni rows vs the E1 JSON of the same tag
    e1_path = RESULTS / f"cc_e1_joint_grid_{tag}.json"
    v1 = None
    if e1_path.exists():
        e1_rows = {r["seed"]: r for r in json.loads(e1_path.read_text(encoding="utf-8"))["per_seed"]}
        mism = {str(r["seed"]): _e1_compare(r, e1_rows[r["seed"]]) for r in per_seed
                if r["seed"] in e1_rows}
        mism = {s: b for s, b in mism.items() if b}
        v1 = {"e1_json": e1_path.name, "bonferroni_matches_e1": not mism, "mismatches": mism}

    out = {"config": {"tag": tag, "L_joint": L_JOINT, "n_chains": N_CHAINS, "chain_labels": CHAIN_LABELS,
                      "lambda_grid": [float(x) for x in LAMBDA_GRID], "dshot_grid": DSHOT_GRID,
                      "fixed_Ms": FIXED_MS, "budgets": BUDGETS, "delta": DELTA_FWER,
                      "level_fixed_sequence": LEVEL_FS, "level_bonferroni": LEVEL_BONF,
                      "alpha_scale": ALPHA_SCALE,
                      "primary_order": "lambda descending (0.60 -> 0.02) in every chain, fixed a priori",
                      "dev_order": "dev p ascending at the same alpha; ties dev coverage desc, lambda asc; "
                                   "dev shots fresh default_rng(3000+seed) per policy",
                      "streams": {"cal": "1000+seed", "test": "2000+seed", "dev_order": "3000+seed"},
                      "selection": "per budget B: max calibration coverage among certified with "
                                   "calibration cost <= B (E1 rule and tie order)"},
           "provenance": _provenance(), "summary": summary, "v1_regression": v1, "per_seed": per_seed}

    print()
    print(f"certified seeds: primary {summary['primary']['certified_seeds']}/{len(files)}  "
          f"bonferroni {summary['bonferroni']['certified_seeds']}/{len(files)}  "
          f"dev_order {summary['dev_order']['certified_seeds']}/{len(files)}")
    print(f"mean certified configurations per seed: primary {summary['primary']['mean_n_certified']:.1f}  "
          f"bonferroni {summary['bonferroni']['mean_n_certified']:.1f}  "
          f"dev_order {summary['dev_order']['mean_n_certified']:.1f}")
    for proc in ("primary", "bonferroni", "dev_order"):
        print(f"\n[{proc}] {'B':>5} | {'selection counts':>40} | {'cov':>6} {'risk':>7} {'cost':>7} {'held':>6}")
        for B in BUDGETS:
            s = summary[proc]["by_budget"][str(B)]
            if not s["deployed_seeds"]:
                print(f"{'':>10}{B:>5} | nothing certified under this budget")
                continue
            cs = ", ".join(f"{k}:{v}" for k, v in sorted(s["selection_counts"].items(), key=lambda x: -x[1]))
            print(f"{'':>10}{B:>5} | {cs:>40} | {s['mean_test_cov']:>6.3f} {s['mean_test_risk']:>7.4f} "
                  f"{s['mean_test_cost']:>7.1f} {s['held']:>3}/{s['deployed_seeds']}")
    if v1 is not None:
        print(f"\nV1 inside main: Bonferroni rows match {e1_path.name}: {v1['bonferroni_matches_e1']}")
    print(f"\nthis tag: primary certified seeds {summary['primary']['certified_seeds']} >= "
          f"Bonferroni {summary['bonferroni']['certified_seeds']}: "
          f"{summary['primary']['certified_seeds'] >= summary['bonferroni']['certified_seeds']}")
    _write_json(out_path, out)

    other = _PAIR.get(tag)
    if other:
        op = RESULTS / f"cc_a1_fixed_sequence_{other}.json"
        if op.exists():
            so = json.loads(op.read_text(encoding="utf-8"))["summary"]
            res = adoption_outcome(summary, so)
            print(f"adoption rule (plan 4.1 step 10) over {tag} and {other}: main procedure = {res} "
                  f"(post-selection guarantee may loosen up to 2*delta)")
    return out


# ---------------------------------------------------------------------------------------
# V2a: synthetic exact-level test
# ---------------------------------------------------------------------------------------
def v2a_procedures(p, o_pri):
    """All procedures of V2a on p [R, 18, 20]. Returns {name: rejection mask}."""
    o_cal = np.argsort(p, axis=-1, kind="stable")            # NC2: calibration (observed) order
    return {"primary": fixed_sequence_reject(p, o_pri, LEVEL_FS),
            "bonferroni": single_config_reject(p, LEVEL_BONF),
            "NC1_no_correction": single_config_reject(p, DELTA_FWER),
            "NC2_calibration_order": fixed_sequence_reject(p, o_cal, LEVEL_FS),
            "NC3_no_between_chain": fixed_sequence_reject(p, o_pri, DELTA_FWER)}


def run_v2a():
    out_path = RESULTS / "cc_a1_fwer_synthetic.json"
    _refuse_existing(out_path)
    d, C, H, R = DELTA_FWER, N_CHAINS, N_LAM, V2A_R
    exact = {
        "Z1": {"primary": 1 - (1 - d / C) ** C, "bonferroni": 1 - (1 - d / (C * H)) ** (C * H),
               "NC1_no_correction": 1 - (1 - d) ** (C * H),
               "NC2_calibration_order": 1 - (1 - d / C) ** (C * H),
               "NC3_no_between_chain": 1 - (1 - d) ** C},
        "Z2": {"primary": 1 - (1 - d / C) ** C,
               "bonferroni": 1 - (1 - d / (C * H)) ** (C * (H - V2A_FALSE_PER_CHAIN))},
    }
    rng = np.random.default_rng(SEED_SYN)
    o_pri = primary_order(LAMBDA_GRID)
    print(f"V2a synthetic exact-level test: R={R}, {C} chains x {H} hypotheses, rng {SEED_SYN} "
          f"(Z1 drawn first, then Z2)")
    res = {}
    # Z1: global null, all p ~ U(0,1) iid
    p1 = rng.random((R, C, H))
    null1 = np.ones((C, H), bool)
    # Z2: positions 1..5 of the primary order false nulls (p=0), the rest U(0,1)
    p2 = rng.random((R, C, H))
    false2 = np.zeros((C, H), bool)
    false2[np.arange(C)[:, None], o_pri[:, :V2A_FALSE_PER_CHAIN]] = True
    p2[:, false2] = 0.0
    null2 = ~false2
    for zname, p, null in (("Z1", p1, null1), ("Z2", p2, null2)):
        rej = v2a_procedures(p, o_pri)
        res[zname] = {}
        for name, r in rej.items():
            fw = float((r & null).any(axis=(-2, -1)).mean())
            rec = {"fwer_hat": fw, "se": float(np.sqrt(max(fw * (1 - fw), 1e-12) / R))}
            if zname == "Z2":
                n_false_rej = (r & false2).sum(axis=(-2, -1))
                rec["all_false_rejected_every_rep"] = bool((n_false_rej == false2.sum()).all())
                rec["min_false_rejected"] = int(n_false_rej.min())
            ex = exact[zname].get(name)
            if ex is not None:
                rec["exact"] = ex
                rec["abs_dev"] = abs(fw - ex)
            res[zname][name] = rec
            print(f"  {zname} {name:<24} FWER {fw:.4f}" + (f"  exact {ex:.4f}" if ex is not None else "")
                  + (f"  false nulls rejected in every rep: {rec['all_false_rejected_every_rep']}"
                     if zname == "Z2" else ""))
    checks = {
        "Z1_primary_within_0.01": res["Z1"]["primary"]["abs_dev"] <= 0.01,
        "Z1_bonferroni_within_0.01": res["Z1"]["bonferroni"]["abs_dev"] <= 0.01,
        "Z2_primary_within_0.01": res["Z2"]["primary"]["abs_dev"] <= 0.01,
        "Z2_bonferroni_within_0.01": res["Z2"]["bonferroni"]["abs_dev"] <= 0.01,
        "Z2_primary_rejects_all_90_false_every_rep": res["Z2"]["primary"]["all_false_rejected_every_rep"],
        "Z1_NC1_above_0.5": res["Z1"]["NC1_no_correction"]["fwer_hat"] > 0.5,
        "Z1_NC2_above_0.5": res["Z1"]["NC2_calibration_order"]["fwer_hat"] > 0.5,
        "Z1_NC3_above_0.5": res["Z1"]["NC3_no_between_chain"]["fwer_hat"] > 0.5,
    }
    ok = all(checks.values())
    for k_, v in checks.items():
        print(f"  check {k_:<45} {'PASS' if v else 'FAIL'}")
    print(f"V2a {'PASS' if ok else 'FAIL'}")
    out = {"config": {"R": R, "rng": SEED_SYN, "draw_order": "Z1 then Z2 from one generator",
                      "n_chains": C, "n_hyp": H, "delta": d, "level_fixed_sequence": LEVEL_FS,
                      "level_bonferroni": LEVEL_BONF, "false_nulls_per_chain_Z2": V2A_FALSE_PER_CHAIN},
           "provenance": _provenance(), "exact": exact, "results": res, "checks": checks, "pass": ok}
    _write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------------------
# V2b: dump-based FWER Monte Carlo
# ---------------------------------------------------------------------------------------
def _resample_counts(acc_flat, err_flat, n_pool, n_cal, R, rng, chunk=100):
    """m, k [R, 360] for R bootstrap draws (with replacement) of n_cal pool instances."""
    A = acc_flat.astype(np.float64)
    E = err_flat.astype(np.float64)
    Ms = np.empty((R, A.shape[0]))
    Ks = np.empty((R, A.shape[0]))
    for s in range(0, R, chunk):
        e = min(R, s + chunk)
        W = np.empty((n_pool, e - s))
        for r in range(e - s):
            W[:, r] = np.bincount(rng.integers(0, n_pool, n_cal), minlength=n_pool)
        Ms[s:e] = (A @ W).T
        Ks[s:e] = (E @ W).T
    return np.rint(Ms).astype(np.int64), np.rint(Ks).astype(np.int64)


def v2b_seed(tag, seed, R=V2B_R):
    d = _load_seed(tag, seed)
    assert int(d["seed"]) == seed
    p_pool = np.concatenate([np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])])
    y_pool = np.concatenate([np.asarray(d["y_cal"]), np.asarray(d["y_test"])]).astype(int)
    n_pool, n_cal = len(y_pool), len(np.asarray(d["y_cal"]))
    acc, err, _ = config_decisions(p_pool, y_pool, SEED_POP, seed)
    m_pop = acc.sum(-1)
    k_pop = err.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_pop = np.where(m_pop > 0, k_pop / np.maximum(m_pop, 1), np.nan)
    m_floor = max(50, math.ceil(0.02 * n_pool))
    valid = (m_pop >= m_floor) & (r_pop > 0)
    big = (m_pop >= 0.2 * n_pool) & (r_pop > 0)
    alphas = {}
    alphas["S1p"] = 0.98 * float(r_pop[big].min()) if big.any() else None
    alphas["S2"] = float(np.median(r_pop[valid])) if valid.any() else None

    # dev quantities (dev split is disjoint from the pool)
    p_dev = np.asarray(d["p_exact_dev"])
    y_dev = np.asarray(d["y_dev"]).astype(int)
    dacc, derr, _ = config_decisions(p_dev, y_dev, SEED_DEV, seed)
    dm, dk = dacc.sum(-1), derr.sum(-1)
    dcov = dm / len(y_dev)
    del dacc, derr

    rng = np.random.default_rng([SEED_POP + seed, 1])
    Ms, Ks = _resample_counts(acc.reshape(L_JOINT, n_pool), err.reshape(L_JOINT, n_pool),
                              n_pool, n_cal, R, rng)
    del acc, err
    Ms = Ms.reshape(R, N_CHAINS, N_LAM)
    Ks = Ks.reshape(R, N_CHAINS, N_LAM)
    o_pri = primary_order(LAMBDA_GRID)

    rec = {"tag": tag, "seed": seed, "n_pool": n_pool, "n_cal": n_cal, "R": R, "m_floor": m_floor,
           "n_valid": int(valid.sum()), "n_big": int(big.sum()), "scenarios": {}}
    for sc in ("S1p", "S2"):
        a = alphas[sc]
        if a is None:
            rec["scenarios"][sc] = {"alpha": None, "excluded": True,
                                    "reason": "no configuration with m_pop >= 0.2 n_pool and R_pop > 0"
                                    if sc == "S1p" else "no valid configuration"}
            continue
        null = np.nan_to_num(r_pop, nan=-1.0) > a          # m_pop = 0 never counts (never rejectable)
        p = binom_pvalues(Ks, Ms, a)
        dp = binom_pvalues(dk, dm, a)
        o_dev = dev_order(dp, dcov, LAMBDA_GRID)
        o_cal = np.argsort(p, axis=-1, kind="stable")
        rej = {"bonferroni": single_config_reject(p, LEVEL_BONF),
               "primary": fixed_sequence_reject(p, o_pri, LEVEL_FS),
               "dev_order": fixed_sequence_reject(p, o_dev, LEVEL_FS),
               "NC1_no_correction": single_config_reject(p, DELTA_FWER),
               "NC2_calibration_order": fixed_sequence_reject(p, o_cal, LEVEL_FS)}
        srec = {"alpha": a, "excluded": False, "n_true_null": int(null.sum()),
                "n_false_null": int(((~null) & (m_pop > 0)).sum()), "procedures": {}}
        for name, r in rej.items():
            x = int((r & null).any(axis=(-2, -1)).sum())
            prec = {"false_rejection_reps": x, "fwer_hat": x / R,
                    "mean_rejections": float(r.sum(axis=(-2, -1)).mean()),
                    "mean_true_rejections": float((r & ~null).sum(axis=(-2, -1)).mean())}
            if name in ("bonferroni", "primary", "dev_order"):
                lb = _cp_lower(x, R, V2B_CONF_ALPHA)
                prec["cp_lower_1m0.05over36"] = lb
                prec["pass"] = lb <= V2B_FWER_BOUND
            if name == "NC1_no_correction":
                lb95 = _cp_lower(x, R, V2B_POWER_ALPHA)
                prec["cp_lower_95"] = lb95
                prec["powered"] = lb95 > V2B_FWER_BOUND
            srec["procedures"][name] = prec
        srec["NC2_minus_primary_fwer"] = (srec["procedures"]["NC2_calibration_order"]["fwer_hat"]
                                          - srec["procedures"]["primary"]["fwer_hat"])
        rec["scenarios"][sc] = srec
        pr = srec["procedures"]
        print(f"  {tag} seed {seed} {sc:<3} alpha={a:.4f} true nulls {srec['n_true_null']:>3}  "
              f"FWER bonf {pr['bonferroni']['fwer_hat']:.4f} prim {pr['primary']['fwer_hat']:.4f} "
              f"dev {pr['dev_order']['fwer_hat']:.4f} | NC1 {pr['NC1_no_correction']['fwer_hat']:.4f} "
              f"(LB95 {pr['NC1_no_correction']['cp_lower_95']:.4f}, powered "
              f"{pr['NC1_no_correction']['powered']}) | NC2 {pr['NC2_calibration_order']['fwer_hat']:.4f}")
    rec["powered"] = any(s.get("procedures", {}).get("NC1_no_correction", {}).get("powered", False)
                         for s in rec["scenarios"].values())
    return rec


def run_v2b(tags=V2B_TAGS, out_path=None):
    out_path = Path(out_path) if out_path else RESULTS / "cc_a1_fwer_mc.json"
    _refuse_existing(out_path)
    print(f"V2b dump-based FWER Monte Carlo: tags {tags}, seeds {V2B_SEEDS} "
          f"(fallback {V2B_FALLBACK_SEEDS}), R={V2B_R}, population shots 7000+seed, "
          f"resampling rng [7000+seed, 1], dev shots 3000+seed")
    per = {}
    fallback_used = {}
    for tag in tags:
        per[tag] = [v2b_seed(tag, s) for s in V2B_SEEDS]
        fallback_used[tag] = False
        if not any(r["powered"] for r in per[tag]):
            print(f"  {tag}: no powered seed among {V2B_SEEDS}; adding fallback seeds {V2B_FALLBACK_SEEDS}")
            fallback_used[tag] = True
            per[tag] += [v2b_seed(tag, s) for s in V2B_FALLBACK_SEEDS]

    combos = []
    for tag in tags:
        for r in per[tag]:
            for sc, s in r["scenarios"].items():
                if s.get("excluded"):
                    continue
                powered = s["procedures"]["NC1_no_correction"]["powered"]
                for name in ("bonferroni", "primary", "dev_order"):
                    pr = s["procedures"][name]
                    combos.append({"tag": tag, "seed": r["seed"], "scenario": sc, "procedure": name,
                                   "fwer_hat": pr["fwer_hat"], "cp_lower": pr["cp_lower_1m0.05over36"],
                                   "pass": pr["pass"], "counts_as_evidence": bool(powered)})
    crit1 = all(c["pass"] for c in combos)
    powered_seeds = {tag: [r["seed"] for r in per[tag] if r["powered"]] for tag in tags}
    crit2 = all(len(v) > 0 for v in powered_seeds.values())
    excluded = [(tag, r["seed"], sc) for tag in tags for r in per[tag]
                for sc, s in r["scenarios"].items() if s.get("excluded")]
    ok = crit1 and crit2
    print(f"  criterion (1) all {len(combos)} valid-procedure combos have CP lower bound "
          f"(conf 1-0.05/36) <= 0.10: {crit1}")
    print(f"  criterion (2) powered seeds per dataset: {powered_seeds} -> {crit2}")
    if excluded:
        print(f"  S1' excluded (no qualifying configuration): {excluded}")
    print(f"V2b {'PASS' if ok else 'FAIL'}" + ("" if crit2 else " (no power: A1 must stop at verification)"))
    out = {"config": {"tags": tags, "seeds": V2B_SEEDS, "fallback_seeds": V2B_FALLBACK_SEEDS, "R": V2B_R,
                      "pool": "calibration + test, shots fixed once per instance",
                      "population_shots": "fresh default_rng(7000+seed) per policy",
                      "resampling_rng": "default_rng([7000+seed, 1]) shared by all scenarios and procedures",
                      "dev_shots": "fresh default_rng(3000+seed) per policy",
                      "m_floor": "max(50, ceil(0.02 n_pool))",
                      "S1p_alpha": "0.98 x min{R_pop: m_pop >= 0.2 n_pool, R_pop > 0}",
                      "S2_alpha": "median R_pop over valid configurations",
                      "criterion1": "one-sided CP lower bound at confidence 1-0.05/36 <= 0.10 for every "
                                    "valid procedure combination (level kept at 1-0.05/36 even if S1' "
                                    "excludes some seeds or fallback seeds are added)",
                      "criterion2": "per dataset, >= 1 seed where NC1 one-sided 95% CP lower bound > 0.10 "
                                    "in S2 or S1'"},
           "provenance": _provenance(), "per_dataset": per, "combos": combos,
           "criterion1_pass": crit1, "criterion2_pass": crit2, "powered_seeds": powered_seeds,
           "fallback_used": fallback_used, "s1p_excluded": excluded, "pass": ok}
    _write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="q12")
    ap.add_argument("--mode", choices=["v1", "v2a", "v2b", "main", "all"], default="main")
    ap.add_argument("--v2b-tags", nargs="+", default=None, help="mode v2b only: dump tags (default q12 sb)")
    ap.add_argument("--v2b-out", default=None, help="mode v2b only: output JSON (default results/cc_a1_fwer_mc.json)")
    ap.add_argument("--log", default=None, help="console log, appended (default results/log_a1_fixed_sequence.txt)")
    a = ap.parse_args()
    if (a.v2b_tags or a.v2b_out) and a.mode != "v2b":
        raise SystemExit("--v2b-tags / --v2b-out are for --mode v2b only")

    tee = _Tee(Path(a.log) if a.log else LOG_PATH)
    sys.stdout = tee
    try:
        print("=" * 100)
        print(f"[{_dt.datetime.now().isoformat(timespec='seconds')}] cc_a1_fixed_sequence.py "
              f"--mode {a.mode} --tag {a.tag}")
        print("=" * 100)
        if a.mode in ("v1", "all"):
            r = run_v1(a.tag)
            if r is not None and not r["pass"]:
                raise SystemExit("V1 FAILED")
        if a.mode in ("v2a", "all"):
            if not run_v2a()["pass"]:
                raise SystemExit("V2a FAILED")
        if a.mode in ("main", "all"):
            run_main(a.tag)
        if a.mode in ("v2b", "all"):
            if not run_v2b(*((a.v2b_tags,) if a.v2b_tags else ()), out_path=a.v2b_out)["pass"]:
                raise SystemExit("V2b FAILED")
        print()
    finally:
        sys.stdout = tee.out
        tee.f.close()


if __name__ == "__main__":
    main()
