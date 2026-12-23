# -*- coding: utf-8 -*-
"""S16 - readout noise under the main procedure (joint grid, fixed-sequence testing) and cause decomposition.

Plan: docs/03_protocols/06_audit_response_plan_v11.md section 3.6 (approved with the required changes of
docs/05_review/15_fable_audit_plan_v11_v01.md, F6). Descriptive analysis, no judgement.

Noise models, error pairs and settings: exactly those of `cc_a3_readout_noise.py` (N0 noiseless reference, N1
stationary, N2 drift kappa 0.5/1/2, N3 block-correlated CV 0.25/0.5/1, four error pairs; 28 settings plus N0),
processed in the order of `settings_grid()`. Noise per split and alpha = 0.8 x dev error of the infinite-shot
decision as the model sees it (noisy dev for N1/N3, noiseless for N0/N2) are computed with A3's functions
(`noise_for`, `Instance.noisy_p1`, the same argmax expression).

Joint grid (E1/A1): 6 policies (fixed M in 64..1024, the manuscript ladder) x 20 lambda (cc_risk_control grid)
x 3 delta_shot = 360 configurations; 18 chains (policy, delta_shot). Certification by fixed-sequence testing
(lambda descending, delta/18 per chain, `cc_a1_fixed_sequence.fixed_sequence_reject`) and by Bonferroni
(delta/360, `single_config_reject`), p-values `binom_pvalues`. Selection per budget B in {256, 1024}: the
certified configuration with the largest calibration coverage among those with calibration cost <= B (E1/A1
rule and tie order). Decisions on the joint grid are evaluated through lookup tables built with
cc_risk_control.cp_bounds / margin_interval (fixed M) and `cc_a3_readout_noise.rule_grid` (ladder); a test
shows they equal `cc_a1_fixed_sequence.config_decisions` on all 360 configurations, and the run checks it
again on the first seed's calibration split.

Streams (plan 3.6): replicate r in 0..2, policy j in 0..5 (M64..M1024, ladder):
  calibration shots of policy j: a fresh np.random.default_rng([6100+seed, r, j])
  test shots of the deployed policy j: a fresh np.random.default_rng([6200+seed, r, j])
  N3 block errors: np.random.default_rng([6000+seed, r, 1]) (A3's stream; dev, cal, test order)
Code-path regression (run start, every seed): no noise, the streams replaced by 1000+seed and 2000+seed for every
policy, all five budgets 64..1024: the fixed-sequence and Bonferroni records must reproduce the stored
`cc_a1_fixed_sequence_<tag>.json` (`procedures.primary` / `procedures.bonferroni`, `by_budget`, `n_certified`,
alpha). Any difference aborts without output.

Targets: main classifiers q12_ts, sb_ts on N0 and all 28 settings; reference circuits q12, sb on N0 and
N2 (kappa = 2, error pair (0.02, 0.10)) only.
Exceedance of a deployment: at least one accepted test input and test selective risk > alpha (zero-acceptance
deployments are counted separately; A1's `held` flag is kept as it is).
Cause decomposition (setting N2_mu0.02_0.1_k2.0 and N0; fixed-sequence; B = 256 and B = 1024 separately; every
deployed (seed, replicate)): accepted test inputs in three disjoint cells
  F: the noisy infinite-shot decision 1{p_1' >= 1/2} differs from the noiseless 1{p_1 >= 1/2}
  L: not F and noiseless margin |2 p_1 - 1| < 0.2
  H: the rest
m_c accepted, k_c errors w.r.t. the true label, e_c = sum over runs (k_c - alpha_s m_c), E = e_F + e_L + e_H.

Intermediate saves: one JSON per setting under --parts-dir (default <AIMLAB>/.tmp/r2_impl_B/s16_parts/<tag>, or
the environment variable QS_S16_PARTS_DIR), written through a temporary file; a later run with the SAME code
(script and module SHA-256) loads finished settings and computes the rest with the same streams. A part file
written by different code is refused.

Usage:
  python scripts/20_analysis/cc_s16_noise_joint.py --tag sb_ts
  python scripts/20_analysis/cc_s16_noise_joint.py --timing-check --tag sb_ts q12_ts   (time only, nothing kept)
Refuses to overwrite its output (use --label for a new name). CPU only, one thread. The console prints progress
only (no analysis value) until the output file is written.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse          # noqa: E402
import hashlib           # noqa: E402
import json              # noqa: E402
import math              # noqa: E402
import platform          # noqa: E402
import re                # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402
import scipy             # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1                       # noqa: E402
import cc_a3_readout_noise as A3                        # noqa: E402
import cc_e1_joint_grid as E1                           # noqa: E402
from cc_risk_control import (LAMBDA_GRID, DSHOT_GRID, cp_bounds, margin_interval)  # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v11.md section 3.6 (S16)"
TAGS = {"q12_ts": "main", "sb_ts": "main", "q12": "reference", "sb": "reference"}
SEEDS = list(range(20))
N_REPS = 3
BUDGETS = (256, 1024)
PROCS = ("fixed_sequence", "bonferroni")
A1_PROC = {"fixed_sequence": "primary", "bonferroni": "bonferroni"}
CAUSE_SETTING = "N2_mu0.02_0.1_k2.0"
REF_SETTINGS = ("N0", CAUSE_SETTING)
DECOMP_SETTINGS = ("N0", CAUSE_SETTING)
LOW_MARGIN = 0.2
SEED_CAL, SEED_TEST, SEED_BLOCK = 6100, 6200, 6000
SPLITS = A3.SPLITS
FIXED_MS = list(E1.FIXED_MS)
N_DSH = len(DSHOT_GRID)
N_LAM = len(LAMBDA_GRID)
N_CHAINS = A1.N_CHAINS
LADDER_PI = len(FIXED_MS)
ORDER = A1.primary_order(LAMBDA_GRID)
MODULES = ("cc_s16_noise_joint.py", "cc_a1_fixed_sequence.py", "cc_a3_readout_noise.py", "cc_e1_joint_grid.py",
           "cc_risk_control.py", "cc_e2_heterogeneity.py", "cc_a2_real_task_gain.py", "cc_s6_early_deferral.py",
           "cc_a4_baselines.py")
A1_KEYS = ("policy", "lambda", "dshot", "cal_cov", "cal_cost", "test_cov", "test_risk", "test_cost", "held")
assert A1.POLICIES == [f"M{M}" for M in FIXED_MS] + ["ladder"] and N_CHAINS == 18 and A1.L_JOINT == 360
assert A1.LEVEL_FS == A1.DELTA_FWER / 18 and A1.LEVEL_BONF == A1.DELTA_FWER / 360


# ------------------------------------------------------------------------------------- lookup tables
def _fixed_tables():
    """und[M][j][k] = lower margin of the level-(1 - delta_shot_j) CP interval at k of M (fixed_decide)."""
    out = {}
    for M in FIXED_MS:
        k = np.arange(M + 1, dtype=float)
        out[M] = [margin_interval(*cp_bounds(k, M, dsh))[0] for dsh in DSHOT_GRID]
    return out


FIX_UND = _fixed_tables()


def grid_decisions(p1, y, rng_for_policy):
    """Acceptance, error and cost of all 360 configurations, A1 chain layout [18, 20, n] / [18, 20].

    p1: P(class 1) per input; rng_for_policy(j) returns a FRESH generator for policy j (0..4 fixed, 5 ladder).
    Same draws as A1's config_decisions (fixed_sim / ladder_sim on [1 - p1, p1])."""
    p1 = np.asarray(p1, float)
    y = np.asarray(y).astype(int)
    P = np.stack([1.0 - p1, p1], 1)
    n = len(y)
    acc = np.zeros((N_CHAINS, N_LAM, n), dtype=bool)
    err = np.zeros((N_CHAINS, N_LAM, n), dtype=bool)
    cost = np.zeros((N_CHAINS, N_LAM))
    lam = np.asarray(LAMBDA_GRID, float)[:, None]
    for pi, M in enumerate(FIXED_MS):
        k = E1.fixed_sim(P, M, rng_for_policy(pi))
        ki = np.rint(k).astype(np.int64)
        wrong = (k / M >= 0.5).astype(np.int8) != y
        for j in range(N_DSH):
            c = pi * N_DSH + j
            a = FIX_UND[M][j][ki][None, :] > lam
            acc[c] = a
            err[c] = a & wrong[None, :]
            cost[c] = float(M)
    traj = E1.ladder_sim(P, rng_for_policy(LADDER_PI))
    for j in range(N_DSH):
        c = LADDER_PI * N_DSH + j
        A, Pr, S = A3.rule_grid(traj, j)
        acc[c] = A.T
        err[c] = (A & (Pr != y[:, None])).T
        cost[c] = S.mean(axis=0)
    return acc, err, cost


def deploy_config(p1, pi, j, h, rng):
    """Test decisions of one configuration (policy pi, delta_shot index j, lambda index h) on a fresh rng."""
    p1 = np.asarray(p1, float)
    P = np.stack([1.0 - p1, p1], 1)
    if pi < LADDER_PI:
        M = FIXED_MS[pi]
        k = E1.fixed_sim(P, M, rng)
        acc = FIX_UND[M][j][np.rint(k).astype(np.int64)] > LAMBDA_GRID[h]
        pred = (k / M >= 0.5).astype(np.int8)
        return acc, pred, float(M)
    A, Pr, S = A3.rule_grid(E1.ladder_sim(P, rng), j)
    return A[:, h].copy(), Pr[:, h].copy(), float(S[:, h].mean())


def select(cert, m_cal, n_cal, cal_cost, budgets):
    """A1/E1 selection: per budget, the first maximum of calibration coverage among certified configurations
    with calibration cost <= B + 1e-9, enumerated in A1's order (chain, then lambda ascending)."""
    certified = [(c, h, int(m_cal[c, h]) / n_cal, float(cal_cost[c, h]))
                 for c in range(N_CHAINS) for h in range(N_LAM) if cert[c, h]]
    out = {}
    for B in budgets:
        cands = [x for x in certified if x[3] <= B + 1e-9]
        out[B] = max(cands, key=lambda x: x[2]) if cands else None
    return certified, out


def cells(acc, pred, y, p1_clean, p1_noisy):
    """Cause decomposition cells F, L, H of the accepted test inputs."""
    acc = np.asarray(acc, bool)
    F = (np.asarray(p1_noisy) >= 0.5) != (np.asarray(p1_clean) >= 0.5)
    L = (~F) & (np.abs(2.0 * np.asarray(p1_clean) - 1.0) < LOW_MARGIN)
    H = (~F) & (~L)
    wrong = np.asarray(pred).astype(int) != np.asarray(y).astype(int)
    return {c: {"m": int((acc & mask).sum()), "k": int((acc & mask & wrong).sum())}
            for c, mask in (("F", F), ("L", L), ("H", H))}


# ------------------------------------------------------------------------------------- one run
def run_one(inst, setting, cal_rng, test_rng, block_rng, budgets=BUDGETS, decompose=False):
    """Certify on calibration and deploy on test for one (seed, replicate, setting)."""
    errs = A3.noise_for(setting, inst, block_rng)
    p = {s: inst.noisy_p1(s, *errs[s]) for s in SPLITS}
    dev_err = float((np.stack([1 - p["dev"], p["dev"]], 1).argmax(1) != inst.y["dev"]).mean())
    alpha = A3.ALPHA_SCALE * dev_err
    yc, yt = inst.y["cal"], inst.y["test"]
    acc, err, cost = grid_decisions(p["cal"], yc, cal_rng)
    m = acc.sum(-1)
    k = err.sum(-1)
    del acc, err
    pv = A1.binom_pvalues(k, m, alpha)
    certs = {"fixed_sequence": A1.fixed_sequence_reject(pv, ORDER, A1.LEVEL_FS),
             "bonferroni": A1.single_config_reject(pv, A1.LEVEL_BONF)}
    row = {"alpha": alpha, "dev_err": dev_err}
    cache = {}
    for proc in PROCS:
        certified, sel = select(certs[proc], m, len(yc), cost, budgets)
        prec = {"n_certified": len(certified), "by_budget": {}}
        for B in budgets:
            s = sel[B]
            if s is None:
                prec["by_budget"][str(B)] = None
                continue
            c, h, ccov, ccost = s
            pi, j = divmod(c, N_DSH)
            if (c, h) not in cache:
                cache[(c, h)] = deploy_config(p["test"], pi, j, h, test_rng(pi))
            a_t, pr_t, tcost = cache[(c, h)]
            m_t = int(a_t.sum())
            k_t = int((pr_t[a_t] != yt[a_t]).sum())
            trisk = float((pr_t[a_t] != yt[a_t]).mean()) if a_t.any() else float("nan")
            rec = {"policy": A1.POLICIES[pi], "lambda": float(LAMBDA_GRID[h]), "dshot": float(DSHOT_GRID[j]),
                   "cal_cov": ccov, "cal_cost": ccost, "test_cov": float(a_t.mean()),
                   "test_risk": None if math.isnan(trisk) else trisk, "test_cost": tcost,
                   "held": bool(trisk <= alpha), "m_test": m_t, "k_test": k_t,
                   "exceed": bool(m_t > 0 and trisk > alpha)}
            if decompose and proc == "fixed_sequence":
                rec["cells"] = cells(a_t, pr_t, yt, inst.p1["test"], p["test"])
            prec["by_budget"][str(B)] = rec
        row[proc] = prec
    return row


def s16_streams(seed, r):
    return (lambda j: np.random.default_rng([SEED_CAL + seed, r, j]),
            lambda j: np.random.default_rng([SEED_TEST + seed, r, j]),
            np.random.default_rng([SEED_BLOCK + seed, r, 1]))


def run_setting(insts, setting, n_reps=None):
    n_reps = N_REPS if n_reps is None else n_reps
    rows = []
    dec = setting["name"] in DECOMP_SETTINGS
    for inst in insts:
        for r in range(n_reps):
            cal_rng, test_rng, block_rng = s16_streams(inst.seed, r)
            row = run_one(inst, setting, cal_rng, test_rng, block_rng, decompose=dec)
            rows.append({"seed": inst.seed, "rep": r, **row})
    return rows


# ------------------------------------------------------------------------------------- checks
N0 = {"name": "N0", "model": "N0", "mu01": 0.0, "mu10": 0.0}


def regression_a1(insts, a1_json):
    """Code path with no noise and the A1 streams reproduces the stored A1 records (all five budgets)."""
    stored = {int(r["seed"]): r for r in a1_json["per_seed"]}
    bad, worst = [], 0.0
    for inst in insts:
        st = stored.get(inst.seed)
        if st is None:
            bad.append(f"seed {inst.seed}: missing in the stored A1 file")
            continue
        row = run_one(inst, N0, lambda j, s=inst.seed: np.random.default_rng(1000 + s),
                      lambda j, s=inst.seed: np.random.default_rng(2000 + s), None, budgets=tuple(A1.BUDGETS))
        if row["alpha"] != st["alpha"]:
            bad.append(f"seed {inst.seed}: alpha {row['alpha']} vs {st['alpha']}")
        for proc in PROCS:
            mine, theirs = row[proc], st["procedures"][A1_PROC[proc]]
            if mine["n_certified"] != theirs["n_certified"]:
                bad.append(f"seed {inst.seed} {proc}: n_certified {mine['n_certified']} vs {theirs['n_certified']}")
            for B in A1.BUDGETS:
                a, b = mine["by_budget"].get(str(B)), theirs["by_budget"].get(str(B))
                if (a is None) != (b is None):
                    bad.append(f"seed {inst.seed} {proc} B={B}: presence {a is not None} vs {b is not None}")
                    continue
                if a is None:
                    continue
                for key in A1_KEYS:
                    x, z = a[key], b[key]
                    if isinstance(z, float) and not isinstance(z, bool) and isinstance(x, float):
                        worst = max(worst, abs(x - z))
                        if abs(x - z) > 1e-12:
                            bad.append(f"seed {inst.seed} {proc} B={B} {key}: {x} vs {z}")
                    elif x != z:
                        bad.append(f"seed {inst.seed} {proc} B={B} {key}: {x} vs {z}")
    return {"pass": not bad, "seeds_compared": len(insts), "budgets": list(A1.BUDGETS),
            "procedures": {p: A1_PROC[p] for p in PROCS}, "max_abs_float_diff": worst, "mismatches": bad}


def lookup_equals_config_decisions(p1, y, seed):
    """Lookup-table decisions == A1.config_decisions on all 360 configurations (A1 calibration streams)."""
    P = np.stack([1.0 - np.asarray(p1, float), np.asarray(p1, float)], 1)
    a_ref, e_ref, c_ref = A1.config_decisions(P, y, A1.SEED_CAL, seed)
    a, e, c = grid_decisions(p1, y, lambda j: np.random.default_rng(A1.SEED_CAL + seed))
    return {"acc_mismatches": int((a != a_ref).sum()), "err_mismatches": int((e != e_ref).sum()),
            "cost_max_abs_diff": float(np.abs(c - c_ref).max()),
            "pass": bool(np.array_equal(a, a_ref) and np.array_equal(e, e_ref) and np.array_equal(c, c_ref))}


# ------------------------------------------------------------------------------------- summaries
def _mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def summarise_setting(rows):
    out = {}
    for proc in PROCS:
        out[proc] = {}
        for B in BUDGETS:
            recs = [(r, r[proc]["by_budget"][str(B)]) for r in rows if r[proc]["by_budget"].get(str(B))]
            ex = [(r, x) for r, x in recs if x["exceed"]]
            sel = {}
            for _, x in recs:
                sel[x["policy"]] = sel.get(x["policy"], 0) + 1
            out[proc][str(B)] = {
                "runs": len(rows), "deployed": len(recs), "exceed_deployments": len(ex),
                "seeds_with_exceedance": sorted({r["seed"] for r, _ in ex}),
                "n_seeds_with_exceedance": len({r["seed"] for r, _ in ex}),
                "exceed_runs": [[r["seed"], r["rep"]] for r, _ in ex],
                "zero_acceptance_deployments": int(sum(1 for _, x in recs if x["m_test"] == 0)),
                "not_held_A1_flag": int(sum(1 for _, x in recs if not x["held"])),
                "runs_with_certified_config": int(sum(1 for r in rows if r[proc]["n_certified"] > 0)),
                "mean_test_cov": _mean([x["test_cov"] for _, x in recs]),
                "mean_test_risk": _mean([x["test_risk"] for _, x in recs]),
                "mean_test_cost": _mean([x["test_cost"] for _, x in recs]),
                "mean_alpha_deployed": _mean([r["alpha"] for r, _ in recs]),
                "selection_counts": sel}
    return out


def decomposition(rows):
    out = {}
    for B in BUDGETS:
        recs = [(r, r["fixed_sequence"]["by_budget"][str(B)]) for r in rows
                if r["fixed_sequence"]["by_budget"].get(str(B))]
        tab = {}
        tot_m = sum(x["cells"][c]["m"] for _, x in recs for c in ("F", "L", "H"))
        for c in ("F", "L", "H"):
            m_c = sum(x["cells"][c]["m"] for _, x in recs)
            k_c = sum(x["cells"][c]["k"] for _, x in recs)
            e_c = float(sum(x["cells"][c]["k"] - r["alpha"] * x["cells"][c]["m"] for r, x in recs))
            tab[c] = {"m": int(m_c), "k": int(k_c), "share_of_accepted": (m_c / tot_m) if tot_m else None,
                      "error_rate": (k_c / m_c) if m_c else None, "e": e_c}
        E = float(sum(tab[c]["e"] for c in tab))
        for c in tab:
            tab[c]["e_over_E"] = (tab[c]["e"] / E) if E != 0 else None
        major = [c for c in tab if E > 0 and tab[c]["e"] > E / 2]
        out[str(B)] = {"procedure": "fixed_sequence", "deployed_runs": len(recs), "accepted_total": int(tot_m),
                       "cells": tab, "E": E,
                       "branch": (f"majority_from_{major[0]}" if major else "mechanism_not_isolated"),
                       "rule": "E > 0 and some e_c > E/2 -> the majority of the excess errors comes from cell c "
                               "(report e_c / E); otherwise keep 'the mechanism was not isolated' (plan 3.6)"}
    return out


def wording_counts(summ):
    """Exceedance comparisons used by the wording rule: each setting against N0 (same procedure, budget,
    streams) and fixed-sequence against Bonferroni (same setting, budget)."""
    out = {}
    base = summ.get("N0")
    for name, s in summ.items():
        rec = {}
        for B in BUDGETS:
            b = str(B)
            fs, bf = s["fixed_sequence"][b], s["bonferroni"][b]
            item = {"fs_minus_bonferroni_seeds": fs["n_seeds_with_exceedance"] - bf["n_seeds_with_exceedance"],
                    "fs_minus_bonferroni_deployments": fs["exceed_deployments"] - bf["exceed_deployments"]}
            if base is not None:
                for proc in PROCS:
                    item[f"{proc}_seeds_minus_N0"] = (s[proc][b]["n_seeds_with_exceedance"]
                                                      - base[proc][b]["n_seeds_with_exceedance"])
                    item[f"{proc}_deployments_minus_N0"] = (s[proc][b]["exceed_deployments"]
                                                            - base[proc][b]["exceed_deployments"])
            rec[b] = item
        out[name] = rec
    return out


# ------------------------------------------------------------------------------------- driver helpers
def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hashes():
    return {m: sha256_file(HERE / m) for m in MODULES}


def target_settings(tag):
    g = A3.settings_grid()
    if TAGS[tag] == "reference":
        g = [s for s in g if s["name"] in REF_SETTINGS]
    return g


def seed_files(instances: Path, tag: str):
    pat = re.compile(rf"^cc_{re.escape(tag)}_seed(\d+)\.npz$")
    out = {}
    for f in instances.glob(f"cc_{tag}_seed*.npz"):
        m = pat.match(f.name)
        if m:
            out[int(m.group(1))] = f
    return out


def default_parts_dir():
    env = os.environ.get("QS_S16_PARTS_DIR")
    return Path(env) if env else ROOT.parents[1] / ".tmp" / "r2_impl_B" / "s16_parts"


def part_path(parts: Path, idx: int, name: str) -> Path:
    return parts / f"{idx:02d}_{name}.json"


def load_part(path: Path, tag, setting, hashes):
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("code_sha256") != hashes:
        raise SystemExit(f"REFUSED: part file {path} was written by different code (hash mismatch)")
    if d.get("tag") != tag or d.get("setting") != setting or d.get("seeds") != SEEDS or d.get("n_reps") != N_REPS:
        raise SystemExit(f"REFUSED: part file {path} does not match tag/setting/seeds/replicates")
    return d["rows"]


def write_json_atomic(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def build_parser():
    ap = argparse.ArgumentParser(description="S16: readout noise under the main procedure (descriptive)")
    ap.add_argument("--tag", required=True, nargs="+", choices=sorted(TAGS))
    ap.add_argument("--label", default=None, help="re-run after an output exists: writes ..._<tag>_<label>.json")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where dumps and the stored A1 file are read")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--parts-dir", default=None, help="intermediate saves (default: QS_S16_PARTS_DIR or "
                                                      "<AIMLAB>/.tmp/r2_impl_B/s16_parts)")
    ap.add_argument("--timing-check", action="store_true",
                    help="time one seed, one replicate, N0 per tag; print the time only; nothing is written")
    return ap


def timing_check(tags, rd: Path):
    for tag in tags:
        files = seed_files(rd / "instances", tag)
        inst = A3.Instance(files[SEEDS[0]], A3.TAGS[tag])
        cal_rng, test_rng, block_rng = s16_streams(inst.seed, 0)
        t0 = time.perf_counter()
        run_one(inst, N0, cal_rng, test_rng, block_rng, decompose=True)
        dt = time.perf_counter() - t0
        n_set = len(target_settings(tag))
        n_runs = len(SEEDS) * N_REPS * n_set
        print(f"timing [{tag}] one run (seed {SEEDS[0]}, replicate 0, N0): {dt:.2f} s; settings {n_set}; "
              f"runs {n_runs} + regression {len(SEEDS)} -> about {(n_runs + len(SEEDS)) * dt / 60:.1f} min",
              flush=True)


def main(argv=None):
    a = build_parser().parse_args(argv)
    rd, od = Path(a.results_dir), Path(a.out_dir)
    if a.timing_check:
        timing_check(a.tag, rd)
        return None
    if len(a.tag) != 1:
        raise SystemExit("one tag per run (the runs go one at a time)")
    tag = a.tag[0]
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    out_path = od / (f"cc_s16_noise_joint_{tag}" + (f"_{a.label}" if a.label else "") + ".json")
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    files = seed_files(rd / "instances", tag)
    if sorted(files) != SEEDS:
        raise SystemExit(f"REFUSED: dump seeds {sorted(files)} differ from the plan {SEEDS}")
    a1_path = rd / f"cc_a1_fixed_sequence_{tag}.json"
    if not a1_path.exists():
        raise SystemExit(f"REFUSED: stored A1 file {a1_path} missing")
    parts = (Path(a.parts_dir) if a.parts_dir else default_parts_dir()) / (tag + (f"_{a.label}" if a.label else ""))
    parts.mkdir(parents=True, exist_ok=True)
    hashes = code_hashes()
    t0 = time.time()
    print(f"[{_now()}] S16 [{tag}] ({TAGS[tag]}) seeds {SEEDS[0]}..{SEEDS[-1]} replicates {N_REPS} "
          f"threads={os.environ.get('OMP_NUM_THREADS')} parts={parts}", flush=True)
    insts = [A3.Instance(files[s], A3.TAGS[tag]) for s in SEEDS]
    for inst, s in zip(insts, SEEDS):
        if inst.seed != s:
            raise SystemExit(f"seed field {inst.seed} differs from file name {files[s].name}")

    lk = lookup_equals_config_decisions(insts[0].p1["cal"], insts[0].y["cal"], insts[0].seed)
    print(f"[{_now()}] lookup tables == A1.config_decisions on seed {insts[0].seed} calibration, 360 configurations: "
          f"{lk['pass']}", flush=True)
    if not lk["pass"]:
        raise SystemExit(f"lookup check failed: {lk}")
    reg = regression_a1(insts, json.loads(a1_path.read_text(encoding="utf-8")))
    print(f"[{_now()}] code-path regression vs {a1_path.name} (no noise, streams 1000+seed / 2000+seed, "
          f"budgets {list(A1.BUDGETS)}, both procedures, {reg['seeds_compared']} seeds): "
          f"{'PASS' if reg['pass'] else 'FAIL'} ({len(reg['mismatches'])} mismatches)", flush=True)
    if not reg["pass"]:
        for x in reg["mismatches"][:40]:
            print("   ", x, flush=True)
        raise SystemExit("code-path regression failed: no output written")

    settings = target_settings(tag)
    grid_names = [s["name"] for s in A3.settings_grid()]
    all_rows = {}
    for st in settings:
        idx = grid_names.index(st["name"])
        pp = part_path(parts, idx, st["name"])
        t1 = time.time()
        if pp.exists():
            rows = load_part(pp, tag, st, hashes)
            how = "loaded from part file"
        else:
            rows = run_setting(insts, st)
            write_json_atomic(pp, {"code_sha256": hashes, "tag": tag, "setting": st, "seeds": SEEDS,
                                   "n_reps": N_REPS, "rows": rows})
            how = "computed and saved"
        all_rows[st["name"]] = rows
        print(f"[{_now()}] setting {idx:02d} {st['name']}: {how} ({time.time() - t1:.0f} s)", flush=True)

    summ = {name: summarise_setting(rows) for name, rows in all_rows.items()}
    out = {"config": {"tag": tag, "role": TAGS[tag], "plan": PLAN, "seeds": SEEDS, "n_reps": N_REPS,
                      "settings": [s["name"] for s in settings], "settings_order": "cc_a3_readout_noise.settings_grid()",
                      "budgets": list(BUDGETS), "procedures": {"fixed_sequence": "lambda descending, delta/18 per chain",
                                                               "bonferroni": "delta/360 per configuration"},
                      "delta": A1.DELTA_FWER, "level_fixed_sequence": A1.LEVEL_FS, "level_bonferroni": A1.LEVEL_BONF,
                      "lambda_grid": [float(x) for x in LAMBDA_GRID], "dshot_grid": [float(x) for x in DSHOT_GRID],
                      "fixed_Ms": FIXED_MS, "alpha_scale": A3.ALPHA_SCALE, "readout": A3.TAGS[tag],
                      "mu_pairs": A3.MU_PAIRS, "kappas": A3.KAPPAS, "cvs": A3.CVS, "block": A3.BLOCK,
                      "streams": {"cal": "fresh default_rng([6100+seed, r, j]) for policy j (0..4 = M64..M1024, "
                                         "5 = ladder)",
                                  "test": "fresh default_rng([6200+seed, r, j]) for the deployed policy j",
                                  "N3_blocks": "default_rng([6000+seed, r, 1]) (A3): dev, cal, test",
                                  "regression": "1000+seed (cal) and 2000+seed (test) for every policy, no noise"},
                      "exceedance": "deployment with at least one accepted test input and test risk > alpha; "
                                    "zero-acceptance deployments counted separately; A1's held flag reported as "
                                    "not_held_A1_flag",
                      "cause_decomposition": {"settings": list(DECOMP_SETTINGS), "procedure": "fixed_sequence",
                                              "budgets": list(BUDGETS), "low_margin": LOW_MARGIN,
                                              "cells": {"F": "1{p1_noisy >= 1/2} != 1{p1_clean >= 1/2}",
                                                        "L": "not F and |2 p1_clean - 1| < 0.2", "H": "the rest"},
                                              "e_c": "sum over deployed runs of (k_c - alpha_s m_c)"}},
           "provenance": {"script_and_modules_sha256": hashes,
                          "dumps_sha256": {files[s].name: sha256_file(files[s]) for s in SEEDS},
                          "stored_a1_file": {a1_path.name: sha256_file(a1_path)},
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "parts_dir": str(parts)},
           "checks": {"lookup_equals_config_decisions_first_seed_cal": lk, "code_path_regression_a1": reg},
           "summary": summ, "wording_counts": wording_counts(summ),
           "cause_decomposition": {name: decomposition(all_rows[name]) for name in DECOMP_SETTINGS
                                   if name in all_rows},
           "rows": all_rows}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    write_json_atomic(out_path, out)
    print(f"[{_now()}] wrote {out_path} (total {time.time() - t0:.0f} s)", flush=True)
    return out


if __name__ == "__main__":
    main()
