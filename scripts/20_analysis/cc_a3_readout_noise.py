# -*- coding: utf-8 -*-
"""A3 - realistic readout-noise models (audit response plan v03, section 4.3).

Three readout-noise models applied to the stored infinite-shot probabilities, then the E3
certification protocol (ladder-only grid, 20 lambda x 3 delta_shot, L = 60, Bonferroni
delta/60, alpha = 0.8 x dev error, deploy the max-calibration-coverage configuration):

  N1 stationary       same readout errors (e01, e10) = (mu01, mu10) on dev, cal and test.
  N2 drift            dev and cal noiseless, test noisy with errors kappa x (mu01, mu10).
  N3 batch-correlated on dev, cal and test, consecutive blocks of 100 instances (stored order)
                      share errors; per block e01 ~ Beta(mean mu01, CV c), e10 ~ Beta(mean mu10,
                      CV c) independently, s = (1-mu)/(c^2 mu) - 1, a = mu s, b = (1-mu) s.

Readout maps
  single wire  p1' = p1 (1 - e10) + (1 - p1) e01
  parity       a weight-w bitstring (n qubits) has its parity flipped with probability
               1/2 [1 - (1 - 2 e10)^w (1 - 2 e01)^(n - w)]; combined with p_hw (class 1 = odd).

Random streams (plan section 1: A3 noise uses 6000+seed)
  replicate r (0..9): ONE generator np.random.default_rng([6000+seed, r]) draws the calibration
      shot trajectory first and then the test shot trajectory (common random numbers across
      all noise settings).
  N3 block errors: np.random.default_rng([6000+seed, r, 1]); draw order dev, cal, test; within a
      split all e01 blocks first, then all e10 blocks.
  V1/V2 regression against E3: calibration 1000+seed, test 2000+seed, single replicate.

The ladder rule is evaluated through lookup tables built with cc_risk_control.cp_bounds and
margin_interval (exactly the same numbers; checked against apply_rule in the tests and at run
start). Shot trajectories are drawn once per replicate and reused across the 60 configurations.

Usage
  python scripts/20_analysis/cc_a3_readout_noise.py --tag q12
  python scripts/20_analysis/cc_a3_readout_noise.py --tag sb --dry-run --seeds 0 1 --reps 2
CPU only. Refuses to overwrite an existing output file.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse          # noqa: E402
import glob              # noqa: E402
import json              # noqa: E402
import platform          # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402
import scipy             # noqa: E402
from scipy.stats import binom  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_risk_control import (LAMBDA_GRID, DSHOT_GRID, L_GRID, DELTA_FWER, STAGES, MMAX,  # noqa: E402
                             RESULTS, cp_bounds, margin_interval, simulate_trajectory,
                             apply_rule)

# ------------------------------------------------------------------ pre-registered grid
MU_PAIRS = [(0.005, 0.02), (0.01, 0.05), (0.02, 0.05), (0.02, 0.10)]
KAPPAS = [0.5, 1.0, 2.0]
CVS = [0.25, 0.5, 1.0]
BLOCK = 100
N_REPS = 10
ALPHA_SCALE = 0.8
STREAM_BASE = 6000
TAGS = {"q12": "wire0", "sb": "wire0", "sb_par": "parity", "q12_ts": "wire0", "sb_ts": "wire0"}
SPLITS = ("dev", "cal", "test")
TH = DELTA_FWER / L_GRID
CONFIGS = [(di, li) for di in range(len(DSHOT_GRID)) for li in range(len(LAMBDA_GRID))]  # E3 order


# ------------------------------------------------------------------ noise maps
def single_wire_noisy(p1, e01, e10):
    """Observed P(read 1) for a single measured wire with asymmetric readout error."""
    return p1 * (1.0 - e10) + (1.0 - p1) * e01


def parity_flip_prob(w, n, e01, e10):
    """P(observed parity differs from true parity) for Hamming weight w out of n qubits."""
    return 0.5 * (1.0 - (1.0 - 2.0 * e10) ** w * (1.0 - 2.0 * e01) ** (n - w))


def parity_noisy(p_hw, e01, e10):
    """Observed P(odd parity) from Hamming-weight probabilities p_hw (n_inst, n+1).

    e01, e10: scalars or per-instance arrays of length n_inst."""
    n = p_hw.shape[1] - 1
    w = np.arange(n + 1)
    e01 = np.asarray(e01, float).reshape(-1, 1)
    e10 = np.asarray(e10, float).reshape(-1, 1)
    f = parity_flip_prob(w[None, :], n, e01, e10)              # (n_inst or 1, n+1)
    odd = (w % 2 == 1)[None, :]
    keep_or_flip = np.where(odd, 1.0 - f, f)                   # P(observed odd | weight w)
    return (p_hw * keep_or_flip).sum(1)


def beta_params(mu, c):
    s = (1.0 - mu) / (c * c * mu) - 1.0
    return mu * s, (1.0 - mu) * s


def block_errors(rng, n, mu01, mu10, c, block=BLOCK):
    """Per-instance (e01, e10) with block-shared Beta draws; c = 0 gives the constant means."""
    nb = -(-n // block)
    if c == 0:
        b01 = np.full(nb, mu01)
        b10 = np.full(nb, mu10)
    else:
        b01 = rng.beta(*beta_params(mu01, c), size=nb) if mu01 > 0 else np.zeros(nb)
        b10 = rng.beta(*beta_params(mu10, c), size=nb) if mu10 > 0 else np.zeros(nb)
    idx = np.arange(n) // block
    return b01[idx], b10[idx]


class Instance:
    """Stored infinite-shot quantities of one seed for one tag."""

    def __init__(self, path, readout):
        d = np.load(path)
        self.seed = int(d["seed"])
        self.readout = readout
        self.y = {s: d[f"y_{s}"].astype(int) for s in SPLITS}
        self.p1 = {s: d[f"p_exact_{s}"][:, 1].astype(float) for s in SPLITS}
        self.p_hw = {s: d[f"p_hw_{s}"].astype(float) for s in SPLITS} if readout == "parity" else None
        if readout == "parity":
            for s in SPLITS:                                     # class 1 = odd parity
                odd = self.p_hw[s][:, 1::2].sum(1)
                if np.abs(odd - self.p1[s]).max() > 1e-12:
                    raise RuntimeError(f"seed {self.seed} {s}: p_exact[:,1] != P(odd)")

    def noisy_p1(self, split, e01, e10):
        """Observed P(class 1). All-zero errors return the stored noiseless p_exact[:,1]."""
        if np.all(np.asarray(e01) == 0) and np.all(np.asarray(e10) == 0):
            return self.p1[split]
        if self.readout == "parity":
            return parity_noisy(self.p_hw[split], e01, e10)
        return single_wire_noisy(self.p1[split], e01, e10)


# ------------------------------------------------------------------ fast ladder rule
def _tables():
    und, ove = [], []
    for dsh in DSHOT_GRID:
        eta = dsh / len(STAGES)
        u_d, o_d = [], []
        for M in STAGES:
            k = np.arange(M + 1, dtype=float)
            lo, hi = cp_bounds(k, M, eta)
            u, o = margin_interval(lo, hi)
            u_d.append(u)
            o_d.append(o)
        und.append(u_d)
        ove.append(o_d)
    return und, ove


UND, OVE = _tables()


def rule_grid(traj, di):
    """apply_rule for all 20 lambdas at delta_shot index di.

    Returns accept (n, 20) bool, pred (n, 20) int8, shots (n, 20) float."""
    lam = LAMBDA_GRID[None, :]
    n = len(traj[0])
    nl = len(LAMBDA_GRID)
    accept = np.zeros((n, nl), bool)
    done = np.zeros((n, nl), bool)
    pred = np.zeros((n, nl), np.int8)
    shots = np.full((n, nl), float(MMAX))
    for si, (M, k) in enumerate(zip(STAGES, traj)):
        ki = np.rint(k).astype(np.int64)
        u = UND[di][si][ki][:, None]
        o = OVE[di][si][ki][:, None]
        acc_now = (~done) & (u > lam)
        def_now = (~done) & (o < lam) & (~acc_now)
        ph = (k / M >= 0.5)[:, None]
        pred = np.where(acc_now, ph.astype(np.int8), pred)
        accept |= acc_now
        stop = acc_now | def_now
        shots = np.where(stop, float(M), shots)
        done |= stop
    return accept, pred, shots


def certify(traj_cal, y_cal, alpha):
    """E3 certification: Bonferroni delta/L, max calibration coverage, first max in E3 order."""
    ms, ks = np.zeros(L_GRID, int), np.zeros(L_GRID, int)
    for di in range(len(DSHOT_GRID)):
        acc, pred, _ = rule_grid(traj_cal, di)
        err = (pred != y_cal[:, None]) & acc
        ms[di * len(LAMBDA_GRID):(di + 1) * len(LAMBDA_GRID)] = acc.sum(0)
        ks[di * len(LAMBDA_GRID):(di + 1) * len(LAMBDA_GRID)] = err.sum(0)
    p = np.ones(L_GRID)
    pos = ms > 0
    p[pos] = binom.cdf(ks[pos], ms[pos], alpha)
    cert = pos & (p <= TH)
    if not cert.any():
        return None
    j = int(np.argmax(np.where(cert, ms, -1)))                # first maximum = E3 strict '>'
    di, li = CONFIGS[j]
    return {"j": j, "di": di, "li": li, "lambda": float(LAMBDA_GRID[li]),
            "dshot": DSHOT_GRID[di], "m_cal": int(ms[j]), "k_cal": int(ks[j]),
            "p_value": float(p[j]), "n_certified_configs": int(cert.sum())}


def block_dispersion(acc, err, block=BLOCK):
    """Pearson dispersion of per-block error counts k_b given accepted counts m_b.

    Under (A1)+(A5) the blocks are exchangeable sub-samples and the index is about 1; it
    estimates Var(k | m) / [m R (1 - R)]. NaN when fewer than 2 blocks have m_b > 0 or R in {0,1}."""
    n = len(acc)
    nb = n // block
    a = acc[:nb * block].reshape(nb, block)
    e = (err & acc)[:nb * block].reshape(nb, block)
    m_b, k_b = a.sum(1).astype(float), e.sum(1).astype(float)
    keep = m_b > 0
    if keep.sum() < 2:
        return float("nan")
    r = k_b.sum() / m_b.sum()
    if r <= 0 or r >= 1:
        return float("nan")
    chi = ((k_b[keep] - m_b[keep] * r) ** 2 / (m_b[keep] * r * (1 - r))).sum()
    return float(chi / (keep.sum() - 1))


# ------------------------------------------------------------------ one replicate
def noise_for(setting, inst, rng_block):
    """Per-split (e01, e10) for a setting. Returns dict split -> (e01, e10)."""
    model, mu01, mu10 = setting["model"], setting["mu01"], setting["mu10"]
    n = {s: len(inst.y[s]) for s in SPLITS}
    if model == "N0":
        return {s: (0.0, 0.0) for s in SPLITS}
    if model == "N1":
        return {s: (mu01, mu10) for s in SPLITS}
    if model == "N2":
        k = setting["kappa"]
        return {"dev": (0.0, 0.0), "cal": (0.0, 0.0), "test": (k * mu01, k * mu10)}
    if model == "N3":
        out = {}
        for s in SPLITS:
            out[s] = block_errors(rng_block, n[s], mu01, mu10, setting["cv"])
        return out
    raise ValueError(model)


def run_replicate(inst, setting, rng_shots, rng_cal=None, rng_test=None, rng_block=None):
    """Certify on calibration and deploy on test for one replicate.

    rng_shots draws calibration then test trajectories; (rng_cal, rng_test) override it for
    the E3-stream regression checks."""
    errs = noise_for(setting, inst, rng_block)
    p = {s: inst.noisy_p1(s, *errs[s]) for s in SPLITS}
    p_clean_test = inst.p1["test"]
    # same expression as E3: argmax of the (2-column) infinite-shot probabilities
    dev_err = float((np.stack([1 - p["dev"], p["dev"]], 1).argmax(1) != inst.y["dev"]).mean())
    alpha = ALPHA_SCALE * dev_err
    rc = rng_cal if rng_cal is not None else rng_shots
    rt = rng_test if rng_test is not None else rng_shots
    traj_c = simulate_trajectory(np.stack([1 - p["cal"], p["cal"]], 1), rc)
    traj_t = simulate_trajectory(np.stack([1 - p["test"], p["test"]], 1), rt)
    row = {"seed": inst.seed, "alpha": alpha, "dev_err": dev_err}
    if setting["model"] == "N3":
        row["e_mean"] = {s: [float(np.mean(errs[s][0])), float(np.mean(errs[s][1]))]
                         for s in SPLITS}
    best = certify(traj_c, inst.y["cal"], alpha)
    if best is None:
        row.update({"certified": False, "violated": False})
        return row
    di, li = best["di"], best["li"]
    acc_c, pred_c, _ = rule_grid(traj_c, di)
    acc_c, pred_c = acc_c[:, li], pred_c[:, li]
    err_c = pred_c != inst.y["cal"]
    acc, pred, sh = rule_grid(traj_t, di)
    acc, pred, sh = acc[:, li], pred[:, li], sh[:, li]
    yt = inst.y["test"]
    m_t = int(acc.sum())
    err_t = pred != yt
    dec_clean = (np.stack([1 - p_clean_test, p_clean_test], 1).argmax(1))
    dec_noisy = (np.stack([1 - p["test"], p["test"]], 1).argmax(1))
    risk = float(err_t[acc].mean()) if m_t else float("nan")
    row.update({
        "certified": True, "lambda": best["lambda"], "dshot": best["dshot"],
        "m_cal": best["m_cal"], "cal_cov": best["m_cal"] / len(inst.y["cal"]),
        "cal_risk": best["k_cal"] / best["m_cal"], "p_value": best["p_value"],
        "n_certified_configs": best["n_certified_configs"],
        "test_cov": m_t / len(yt), "test_risk": risk,
        "violated": bool(m_t > 0 and risk > alpha),
        "mean_shots": float(sh.mean()), "m_test": m_t,
        "n_disagree_clean": int((pred[acc] != dec_clean[acc]).sum()),
        "n_disagree_noisy": int((pred[acc] != dec_noisy[acc]).sum()),
        "disp_cal": block_dispersion(acc_c, err_c),
        "disp_test": block_dispersion(acc, err_t),
    })
    return row


def run_setting(insts, setting, n_reps=N_REPS):
    rows = []
    for inst in insts:
        for r in range(n_reps):
            rng_shots = np.random.default_rng([STREAM_BASE + inst.seed, r])
            rng_block = np.random.default_rng([STREAM_BASE + inst.seed, r, 1])
            row = run_replicate(inst, setting, rng_shots, rng_block=rng_block)
            row["rep"] = r
            rows.append(row)
    return rows


def _nanmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def summarize(rows):
    cert = [r for r in rows if r["certified"]]
    n_acc = sum(r["m_test"] for r in cert)
    s = {"n": len(rows), "n_certified": len(cert),
         "violations": int(sum(r["violated"] for r in rows)),
         "seeds_with_violation": len({r["seed"] for r in rows if r["violated"]}),
         "max_violations_one_seed": max([sum(1 for r in rows if r["violated"] and r["seed"] == sd)
                                         for sd in {r["seed"] for r in rows}] or [0]),
         "mean_alpha": _nanmean([r["alpha"] for r in rows])}
    if cert:
        s.update({
            "mean_test_cov": _nanmean([r["test_cov"] for r in cert]),
            "mean_test_risk": _nanmean([r["test_risk"] for r in cert]),
            "mean_cal_cov": _nanmean([r["cal_cov"] for r in cert]),
            "max_gap": float(np.nanmax([r["test_risk"] - r["alpha"] for r in cert])
                             if any(np.isfinite(r["test_risk"]) for r in cert) else float("nan")),
            "mean_shots": _nanmean([r["mean_shots"] for r in cert]),
            "n_accepted_test": int(n_acc),
            "disagree_clean_pooled": (sum(r["n_disagree_clean"] for r in cert) / n_acc) if n_acc else float("nan"),
            "disagree_noisy_pooled": (sum(r["n_disagree_noisy"] for r in cert) / n_acc) if n_acc else float("nan"),
            "disagree_clean_mean": _nanmean([r["n_disagree_clean"] / r["m_test"] if r["m_test"] else np.nan
                                             for r in cert]),
            "disagree_noisy_mean": _nanmean([r["n_disagree_noisy"] / r["m_test"] if r["m_test"] else np.nan
                                             for r in cert]),
            "disp_cal_mean": _nanmean([r["disp_cal"] for r in cert]),
            "disp_test_mean": _nanmean([r["disp_test"] for r in cert]),
            "lambda_mean": _nanmean([r["lambda"] for r in cert]),
        })
    return s


def settings_grid():
    out = [{"name": "N0", "model": "N0", "mu01": 0.0, "mu10": 0.0}]
    for mu01, mu10 in MU_PAIRS:
        out.append({"name": f"N1_mu{mu01}_{mu10}", "model": "N1", "mu01": mu01, "mu10": mu10})
    for mu01, mu10 in MU_PAIRS:
        for k in KAPPAS:
            out.append({"name": f"N2_mu{mu01}_{mu10}_k{k}", "model": "N2", "mu01": mu01,
                        "mu10": mu10, "kappa": k})
    for mu01, mu10 in MU_PAIRS:
        for c in CVS:
            out.append({"name": f"N3_mu{mu01}_{mu10}_c{c}", "model": "N3", "mu01": mu01,
                        "mu10": mu10, "cv": c})
    return out


# ------------------------------------------------------------------ verification
def check_fast_rule(insts, n_check=2):
    """Lookup-table rule equals cc_risk_control.apply_rule on real trajectories."""
    worst = 0
    for inst in insts[:n_check]:
        rng = np.random.default_rng([STREAM_BASE + inst.seed, 99])
        p = inst.p1["cal"]
        traj = simulate_trajectory(np.stack([1 - p, p], 1), rng)
        for di, dsh in enumerate(DSHOT_GRID):
            A, P, S = rule_grid(traj, di)
            for li in (0, 5, 10, 19):
                a, pr, sh = apply_rule(traj, LAMBDA_GRID[li], dsh)
                worst += int((a != A[:, li]).sum() + (pr != P[:, li]).sum() + (sh != S[:, li]).sum())
    return worst == 0, worst


def e3_regression(insts, e3_json, eps_map):
    """V1/V2: N2 single-wire mode with E3 streams reproduces E3 rows. eps_map: eps -> e."""
    out = {}
    for eps, e in eps_map.items():
        ref = {r["seed"]: r for r in e3_json["by_eps"][eps]["rows"]}
        setting = {"model": "N2", "mu01": e, "mu10": e, "kappa": 1.0}
        max_diff, n_cmp, viol_ref, viol_new = 0.0, 0, 0, 0
        for inst in insts:
            if inst.seed not in ref:
                continue
            row = run_replicate(inst, setting, None,
                                rng_cal=np.random.default_rng(1000 + inst.seed),
                                rng_test=np.random.default_rng(2000 + inst.seed))
            rr = ref[inst.seed]
            n_cmp += 1
            for a, b in ((row.get("test_cov", 0.0), rr["cov"]), (row["alpha"], rr["alpha"])):
                max_diff = max(max_diff, abs(a - b))
            ra, rb = row.get("test_risk", float("nan")), rr["risk"]
            if np.isfinite(ra) or np.isfinite(rb):
                max_diff = max(max_diff, abs(ra - rb) if np.isfinite(ra) and np.isfinite(rb) else np.inf)
            viol_ref += int(rr["violated"])
            viol_new += int(row["violated"])
        out[eps] = {"e01_e10": e, "seeds_compared": n_cmp, "max_abs_diff": max_diff,
                    "violations_e3": viol_ref, "violations_a3": viol_new,
                    "pass": bool(n_cmp == len([i for i in insts if i.seed in ref]) and n_cmp > 0
                                 and max_diff <= 1e-12 and viol_ref == viol_new)}
    return out


def parity_bruteforce_check(n_states=30, seed=0):
    """V3: parity flip formula vs exact bit-flip channel on random states, n = 3..8."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for n in range(3, 9):
        xs = np.arange(2 ** n)
        bits = ((xs[:, None] >> np.arange(n)[None, :]) & 1)          # (2^n, n)
        wt = bits.sum(1)
        for _ in range(n_states):
            q = rng.dirichlet(np.full(2 ** n, 0.3))
            e01, e10 = rng.uniform(0, 0.3), rng.uniform(0, 0.3)
            # exact channel: observed bit = true bit flipped w.p. e10 (if 1) or e01 (if 0)
            flip = np.where(bits[:, None, :] == 1, e10, e01)            # (true, ., n)
            same = bits[:, None, :] == bits[None, :, :]
            kern = np.where(same, 1 - flip, flip).prod(2)             # P(obs y | true x)
            q_obs = q @ kern
            brute = q_obs[wt % 2 == 1].sum()
            p_hw = np.bincount(wt, weights=q, minlength=n + 1)[None, :]
            formula = parity_noisy(p_hw, e01, e10)[0]
            worst = max(worst, abs(brute - formula))
    return worst <= 1e-12, worst


def v4_check(insts, mu=(0.02, 0.10), n_reps=2):
    """V4: N3 with c = 0 equals N1 row by row."""
    s1 = {"model": "N1", "mu01": mu[0], "mu10": mu[1]}
    s3 = {"model": "N3", "mu01": mu[0], "mu10": mu[1], "cv": 0.0}
    r1 = run_setting(insts, s1, n_reps)
    r3 = run_setting(insts, s3, n_reps)
    keys = ["alpha", "certified", "lambda", "dshot", "test_cov", "test_risk", "mean_shots",
            "n_disagree_clean", "n_disagree_noisy", "violated"]
    bad = 0
    for a, b in zip(r1, r3):
        for k in keys:
            va, vb = a.get(k), b.get(k)
            if isinstance(va, float) and isinstance(vb, float) and np.isnan(va) and np.isnan(vb):
                continue
            bad += int(va != vb)
    return bad == 0, bad, len(r1)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(TAGS))
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--reps", type=int, default=N_REPS)
    ap.add_argument("--dry-run", action="store_true", help="do not write the output JSON")
    ap.add_argument("--out-dir", default=None, help="output folder (default results/)")
    a = ap.parse_args()

    out_path = (Path(a.out_dir) if a.out_dir else RESULTS) / f"cc_a3_readout_noise_{a.tag}.json"
    if not a.dry_run and out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    if not a.dry_run and (a.seeds is not None or a.reps != N_REPS):
        raise SystemExit("subset runs must use --dry-run")

    readout = TAGS[a.tag]
    files = sorted(glob.glob(str(RESULTS / "instances" / f"cc_{a.tag}_seed*.npz")),
                   key=lambda f: int(Path(f).stem.split("seed")[1]))
    insts = [Instance(f, readout) for f in files]
    if a.seeds is not None:
        insts = [i for i in insts if i.seed in set(a.seeds)]
    print(f"A3 readout noise | tag={a.tag} readout={readout} seeds={[i.seed for i in insts]} "
          f"reps={a.reps}", flush=True)
    t0 = time.time()

    ver = {}
    ok, worst = check_fast_rule(insts)
    ver["fast_rule_equals_apply_rule"] = {"pass": ok, "mismatches": worst}
    print(f"  fast rule == apply_rule: {ok} ({worst} mismatches)", flush=True)
    ok, worst = parity_bruteforce_check()
    ver["V3_parity_bruteforce"] = {"pass": ok, "max_abs_err": worst, "n_range": [3, 8],
                                   "states_per_n": 30}
    print(f"  V3 parity formula vs brute force: {ok} (max err {worst:.2e})", flush=True)
    e3_file = RESULTS / f"cc_e3_drift_{a.tag}.json"
    if a.tag in ("q12", "q12_ts") and e3_file.exists():
        e3 = json.loads(e3_file.read_text(encoding="utf-8"))
        r = e3_regression(insts, e3, {"0.0": 0.0})
        ver["V1_e3_eps0"] = r["0.0"]
        r2 = e3_regression(insts, e3, {"0.05": 0.025, "0.1": 0.05})
        ver["V2_e3_depolarising"] = r2
        print(f"  V1 (E3 eps=0): {ver['V1_e3_eps0']}", flush=True)
        for k, v in r2.items():
            print(f"  V2 (E3 eps={k}): {v}", flush=True)
    else:
        ver["V1_e3_eps0"] = {"pass": None, "note": f"no E3 file for tag {a.tag}; V1 is q12 only"}
        ver["V2_e3_depolarising"] = {"pass": None, "note": "V2 is q12 only (single-wire E3)"}
    ok, bad, n = v4_check(insts[:3])
    ver["V4_N3_c0_equals_N1"] = {"pass": ok, "mismatches": bad, "rows_compared": n,
                                 "mu": [0.02, 0.10], "seeds": [i.seed for i in insts[:3]],
                                 "reps": 2}
    print(f"  V4 N3(c=0) == N1: {ok} ({bad} mismatches over {n} rows)", flush=True)

    required = [ver["fast_rule_equals_apply_rule"]["pass"], ver["V3_parity_bruteforce"]["pass"],
                ver["V4_N3_c0_equals_N1"]["pass"]]
    if a.tag in ("q12", "q12_ts"):
        required += [ver["V1_e3_eps0"]["pass"]] + [v["pass"] for v in ver["V2_e3_depolarising"].values()]
    if not all(required):
        raise SystemExit(f"verification failed: {json.dumps(ver, indent=1, default=float)}")

    out = {"config": {
        "plan": "docs/03_protocols/06_audit_response_plan_v03.md section 4.3",
        "tag": a.tag, "readout": readout, "seeds": [i.seed for i in insts], "reps": a.reps,
        "mu_pairs": MU_PAIRS, "kappas": KAPPAS, "cvs": CVS, "block": BLOCK,
        "alpha_scale": ALPHA_SCALE, "delta_fwer": DELTA_FWER, "L": L_GRID,
        "bonferroni_threshold": TH, "lambda_grid": LAMBDA_GRID.tolist(), "dshot_grid": DSHOT_GRID,
        "stages": STAGES,
        "streams": {"shots": "np.random.default_rng([6000+seed, r]): calibration trajectory, "
                             "then test trajectory, shared across all settings",
                    "N3_blocks": "np.random.default_rng([6000+seed, r, 1]): dev, cal, test; "
                                 "per split all e01 blocks then all e10 blocks",
                    "V1_V2": "calibration 1000+seed, test 2000+seed (E3 streams)"},
        "definitions": {
            "alpha": "0.8 x dev error of the infinite-shot decision on the dev split as seen by "
                     "the model (noisy for N1/N3, noiseless for N0/N2)",
            "violated": "certified, at least one accepted test decision, test risk > alpha",
            "mean_test_cov/risk/shots": "means over certified replicates (risk: replicates with "
                                        "m_test > 0)",
            "disagree_clean": "accepted test decisions whose prediction differs from argmax of the "
                              "NOISELESS stored p_exact (infinite-shot decision)",
            "disagree_noisy": "same against argmax of the noisy test probabilities (noisy limit)",
            "disp_cal/disp_test": "Pearson dispersion of per-block (100 instances, stored order) "
                                  "error counts k_b given accepted counts m_b at the deployed "
                                  "configuration; estimates Var(k|m)/(m R(1-R)); about 1 under "
                                  "(A1)+(A5)",
            "N0": "noiseless reference with the A3 shot streams (not part of the error grid)"},
        "provenance": {"script": "scripts/20_analysis/cc_a3_readout_noise.py",
                       "python": platform.python_version(), "numpy": np.__version__,
                       "scipy": scipy.__version__,
                       "inputs": [str(Path(f).relative_to(RESULTS.parent)).replace("\\", "/")
                                  for f in files if any(Path(f).stem.endswith(f"seed{i.seed}")
                                                        for i in insts)],
                       "date": time.strftime("%Y-%m-%d %H:%M:%S")}},
        "verification": ver, "settings": {}}

    print(f"\n{'setting':<28}{'cert':>6}{'viol':>6}{'cov':>8}{'risk':>8}{'alpha':>8}"
          f"{'shots':>8}{'dis_cl':>8}{'dis_no':>8}{'phi_c':>7}{'phi_t':>7}", flush=True)
    for st in settings_grid():
        rows = run_setting(insts, st, a.reps)
        sm = summarize(rows)
        out["settings"][st["name"]] = {"setting": st, "summary": sm, "rows": rows}
        print(f"{st['name']:<28}{sm['n_certified']:>6}{sm['violations']:>6}"
              f"{sm.get('mean_test_cov', np.nan):>8.3f}{sm.get('mean_test_risk', np.nan):>8.4f}"
              f"{sm['mean_alpha']:>8.4f}{sm.get('mean_shots', np.nan):>8.1f}"
              f"{sm.get('disagree_clean_pooled', np.nan):>8.4f}"
              f"{sm.get('disagree_noisy_pooled', np.nan):>8.4f}"
              f"{sm.get('disp_cal_mean', np.nan):>7.2f}{sm.get('disp_test_mean', np.nan):>7.2f}",
              flush=True)
        if st["model"] == "N1" and sm["violations"] > 30:
            print(f"  !! investigation trigger: {sm['violations']} > 30 violations", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    print(f"\nelapsed {out['elapsed_sec']} s", flush=True)
    if a.dry_run:
        print("dry run: nothing written")
        return
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    out_path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
