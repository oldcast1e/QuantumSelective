# -*- coding: utf-8 -*-
"""S1 - per-seed re-analysis of the E2 heterogeneity sweep (plan v08, section 3.1).

Plan:  docs/03_protocols/06_audit_response_plan_v08.md section 3.1
Audit: docs/05_review/05_fable_audit_plan_v08.md section 1.4, reading 1
       (the "interval" of the reporting rule is the two-sided 95% t interval; the bootstrap
       percentile interval is an auxiliary value reported next to it).

What is recomputed. Everything is identical to `cc_e2_heterogeneity.py` (imported, not copied):
the temperature mixture (T_easy 0.3, T_hard 2.5, h in {0, .15, .3, .5, .7, .85, 1}), the mixture
stream default_rng(50000 + seed) consumed in the order dev, cal, test, the calibration shot stream
default_rng(1000 + seed) (fresh per fixed M and for the ladder), the test shot stream
default_rng(2000 + seed), the per-family grid (28 lambda x 3 delta_shot = 84 points, Bonferroni
delta / 84 inside each policy family) and alpha = 0.8 x error rate of the (transformed) classifier on
the dev labels. Only the aggregation differs.

Per h and seed the script stores: the certified ladder (test coverage, mean test shots), the certified
fixed policies (test coverage per M), the per-seed gain g defined in `cc_a2_real_task_gain.py`

    ladder certified:      g = cov_lad - max{cov_M : M <= shots_lad, M certified}   (empty set -> 0)
    ladder not certified:  g = -max{cov_M : M certified, any M}                      (0 if none)

whether the ladder is non-dominated (E2 `dominated`, certified fixed policies only) and which fixed
budgets it strictly dominates. Aggregates per h (denominator always the number of seeds, 20): mean g,
sample SD (ddof 1), two-sided 95% t interval, median, bootstrap percentile interval (seeds resampled
10,000 times, a fresh default_rng(53000) per cell so a cell does not depend on which other cells ran),
number of seeds with g > 0 (g = 0 is not positive) with the one-sided sign-test p value, and the OLD
aggregate definition (seed-averaged coverage and shots, best seed-averaged fixed coverage within the
ladder's seed-averaged shots) for continuity with `cc_e2_heterogeneity_<tag>.json`.

Variants.
  orig     labels as stored in the dump (the original E2 experiment).
  relabel  after the temperature transform the labels of dev, cal and test are redrawn from the
           transformed class-1 probability: rng = default_rng([52000 + seed, split]), split = 0 (dev),
           1 (cal), 2 (test), y_new = (rng.random(n) < p_new[:, 1]).astype(int); alpha is 0.8 x error
           rate of the transformed classifier on the redrawn dev labels. This is a simulation with
           synthetic labels, not a real task, and alpha changes with h, so it may be used only to
           compare the ladder with fixed budgets at the same h.

Built-in verification (stored under "verification" in the output JSON):
  (i)   old aggregate vs results/cc_e2_heterogeneity_<tag>.json when that file exists (variant orig),
  (ii)  Credit Card orig variant vs the independent review values (tag q12 only, tolerance 1e-3),
  (iii) hard-component share vs h and the empirical error rate of the redrawn labels vs the expected
        error of the transformed probabilities, both within 4 standard errors.

Usage:  python cc_e2r_perseed.py --tag q12 --variant all
Refuses to run if the output JSON exists. CPU only: no torch / pennylane import.
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np
from scipy import stats
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cc_e2_heterogeneity as E2                                  # noqa: E402
from cc_risk_control import DSHOT_GRID, DELTA_FWER, RESULTS       # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v08.md section 3.1"
FIXED_MS = E2.FIXED_MS
DEFAULT_H = [0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]
DEFAULT_T_EASY, DEFAULT_T_HARD, DEFAULT_ALPHA_SCALE = 0.3, 2.5, 0.8
N_SEEDS = 20
N_BOOT = 10_000
BOOT_SEED = 53_000
MIX_STREAM = 50_000
RELABEL_STREAM = 52_000
SPLITS = {"dev": 0, "cal": 1, "test": 2}
Z_LIMIT = 4.0
VARIANTS = ("orig", "relabel")

# Independent review values (docs/05_review/07_fable_prewriting_review_v01.md rows C1 to C5; plan v08
# section 2 item 2): h -> (mean per-seed gain, number of seeds with g > 0). Credit Card (tag q12) only.
REVIEW_REF = {"q12": {0.0: (0.002, 12), 0.5: (0.004, 14), 0.7: (0.0567, 11),
                      0.85: (0.022, 15), 1.0: (0.031, 16)}}
REVIEW_TOL = 1e-3


# ---- mixture and labels ---------------------------------------------------------------------
def hard_mask_replay(rng, n, h):
    """Replay the Bernoulli draw of `E2.mix` on a copy of the generator (does not advance `rng`)."""
    return copy.deepcopy(rng).random(n) < h


def mix_checked(p, h, rng, t_easy, t_hard):
    """`E2.mix` plus the realised hard-component mask. The stream consumption is exactly E2's."""
    hard = hard_mask_replay(rng, len(p), h)
    out = E2.mix(p, h, rng, t_easy, t_hard)
    assert np.array_equal(out[hard], E2.temper(p[hard], t_hard)) if hard.any() else True
    assert np.array_equal(out[~hard], E2.temper(p[~hard], t_easy)) if (~hard).any() else True
    return out, hard


def redraw_labels(p_new, seed, split):
    """Variant relabel: y_new ~ Bernoulli(p_new[:, 1]) with the split-specific stream."""
    rng = np.random.default_rng([RELABEL_STREAM + int(seed), int(split)])
    return (rng.random(len(p_new)) < p_new[:, 1]).astype(int)


def label_check(p, y):
    """Empirical error rate of argmax(p) on y against its expectation under y ~ Bernoulli(p[:, 1])."""
    pred = p.argmax(1)
    e = 1.0 - p[np.arange(len(p)), pred]              # P(y != pred) per instance
    n = len(p)
    exp_err = float(e.mean())
    se = float(math.sqrt(float((e * (1.0 - e)).sum())) / n)
    emp = float((pred != y).mean())
    z = (emp - exp_err) / se if se > 0 else (0.0 if emp == exp_err else float("inf"))
    return {"n": int(n), "emp_err": emp, "exp_err": exp_err, "se": se, "z": float(z)}


def share_check(hard, h):
    n = len(hard)
    share = float(hard.mean())
    se = math.sqrt(h * (1.0 - h) / n)
    z = (share - h) / se if se > 0 else (0.0 if share == h else float("inf"))
    return {"n": int(n), "share": share, "se": float(se), "z": float(z)}


# ---- policies, certification, gain ------------------------------------------------------------
class Memo:
    """Cache decide(lam, dshot) results; the decisions do not depend on the labels, so the
    variants of one (seed, h) share the calibration decisions."""

    def __init__(self, fn):
        self.fn, self.cache, self.calls = fn, {}, 0

    def __call__(self, lam, dsh):
        key = (float(lam), float(dsh))
        if key not in self.cache:
            self.cache[key] = self.fn(lam, dsh)
            self.calls += 1
        return self.cache[key]


def gain_from_records(fixed, lad):
    """Per-seed gain g (A2 definition), ladder non-dominance and strictly dominated budgets.

    fixed: {M: {"certified": bool, "test_cov": float, ...}}; lad: {"certified": bool, "test_cov",
    "test_shots"}. Returns (g, ladder_nondominated or None, [M strictly dominated by the ladder]).
    """
    cert_fixed = {int(M): v for M, v in fixed.items() if v["certified"]}
    if lad["certified"]:
        pool = [v["test_cov"] for M, v in cert_fixed.items() if M <= lad["test_shots"]]
        g = lad["test_cov"] - (max(pool) if pool else 0.0)
        pts = [(v["test_cov"], float(M)) for M, v in cert_fixed.items()]
        nondom = not E2.dominated(lad["test_cov"], lad["test_shots"], pts)
        dominates = sorted(M for M, v in cert_fixed.items()
                           if E2.dominated(v["test_cov"], float(M), [(lad["test_cov"], lad["test_shots"])]))
        return float(g), bool(nondom), dominates
    best = max([v["test_cov"] for v in cert_fixed.values()], default=0.0)
    return (0.0 if best == 0 else -float(best)), None, []


class SeedSim:
    """Calibration and test shot simulations for one (seed, h) on the transformed probabilities."""

    def __init__(self, seed, pc, pt):
        self.seed, self.pt = int(seed), pt
        self.decide = {}
        for M in FIXED_MS:
            kc = E2.fixed_sim(pc, M, np.random.default_rng(1000 + self.seed))
            self.decide[M] = Memo(lambda lam, dsh, kc=kc, M=M: E2.fixed_decide(kc, M, lam, dsh))
        trc = E2.ladder_sim(pc, np.random.default_rng(1000 + self.seed))
        self.decide["ladder"] = Memo(lambda lam, dsh: E2.ladder_decide(trc, lam, dsh)[:2])
        self._kt = {}
        self._lt = None

    def run(self, yc, yt, alpha):
        seed, pt = self.seed, self.pt
        fixed = {}
        for M in FIXED_MS:
            b = E2.certify(self.decide[M], yc, alpha)
            if b is None:
                fixed[M] = {"certified": False}
                continue
            if M not in self._kt:
                self._kt[M] = E2.fixed_sim(pt, M, np.random.default_rng(2000 + seed))
            ac, pr = E2.fixed_decide(self._kt[M], M, b[1], b[2])
            cov = float(ac.mean()) if ac.any() else 0.0
            risk = float((pr[ac] != yt[ac]).mean()) if ac.any() else 0.0
            fixed[M] = {"certified": True, "lambda": float(b[1]), "dshot": float(b[2]),
                        "cal_accepted": int(b[0]), "test_cov": cov, "test_risk": risk,
                        "test_risk_held": bool(risk <= alpha)}
        b = E2.certify(self.decide["ladder"], yc, alpha)
        lad = {"certified": b is not None}
        if b is not None:
            if self._lt is None:
                self._lt = E2.ladder_sim(pt, np.random.default_rng(2000 + seed))
            ac, pr, sh = E2.ladder_decide(self._lt, b[1], b[2])
            risk = float((pr[ac] != yt[ac]).mean()) if ac.any() else 0.0
            lad.update({"lambda": float(b[1]), "dshot": float(b[2]), "cal_accepted": int(b[0]),
                        "test_cov": float(ac.mean()), "test_shots": float(sh.mean()),
                        "test_risk": risk, "test_risk_held": bool(risk <= alpha)})
        g, nondom, dominates = gain_from_records(fixed, lad)
        return {"seed": seed, "alpha": float(alpha), "fixed": {str(M): v for M, v in fixed.items()},
                "ladder": lad, "g": g, "ladder_nondominated": nondom,
                "fixed_Ms_strictly_dominated_by_ladder": dominates}


# ---- aggregation ------------------------------------------------------------------------------
def aggregate(g, n_boot=N_BOOT, boot_seed=BOOT_SEED):
    g = np.asarray(g, float)
    n = len(g)
    mean, sd = float(g.mean()), float(g.std(ddof=1))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    half = tcrit * sd / math.sqrt(n)
    idx = np.random.default_rng(boot_seed).integers(0, n, size=(n_boot, n))
    lo_b, hi_b = np.percentile(g[idx].mean(axis=1), [2.5, 97.5])
    n_pos = int((g > 0).sum())
    return {"n_seeds": n, "mean_g": mean, "sd_g_ddof1": sd, "t_stat": (mean / (sd / math.sqrt(n))) if sd > 0 else None,
            "t_crit_975": tcrit, "ci95_t": [mean - half, mean + half],
            "ci95_t_excludes_0": bool(mean - half > 0 or mean + half < 0),
            "median_g": float(np.median(g)),
            "ci95_boot_pct": [float(lo_b), float(hi_b)], "n_boot": int(n_boot), "boot_seed": int(boot_seed),
            "n_g_positive": n_pos,
            "sign_test_p_one_sided": float(binom.sf(n_pos - 1, n, 0.5)) if n_pos > 0 else 1.0,
            "g_min": float(g.min()), "g_max": float(g.max())}


def _mean_or_none(v):
    return float(np.mean(v)) if len(v) else None


def old_aggregate(rows, margins):
    """The aggregate of `cc_e2_heterogeneity.py`: fixed-M means over the seeds where that M is certified,
    ladder means over the seeds where the ladder is certified, plus the old gain definition."""
    fixed = {}
    for M in FIXED_MS:
        cov = [r["fixed"][str(M)]["test_cov"] for r in rows if r["fixed"][str(M)]["certified"]]
        fixed[f"M{M}"] = {"cov": _mean_or_none(cov), "shots": float(M), "n_certified": len(cov)}
    lad = [r["ladder"] for r in rows if r["ladder"]["certified"]]
    lcov = _mean_or_none([x["test_cov"] for x in lad])
    lsh = _mean_or_none([x["test_shots"] for x in lad])
    wins = sum(1 for r in rows if r["ladder"]["certified"] and r["ladder_nondominated"])
    out = {"mean_margin": float(np.mean(margins)), "fixed": fixed,
           "ladder": {"cov": lcov, "shots": lsh, "n_certified": len(lad)},
           "ladder_nondominated_seeds": int(wins), "seeds_evaluated": len(lad)}
    if lcov is not None:
        pool = [v["cov"] for M, v in ((M, fixed[f"M{M}"]) for M in FIXED_MS)
                if M <= lsh and v["cov"] is not None]
        best = max(pool) if pool else 0.0
        out["old_gain_abs"] = float(lcov - best)
        out["old_gain_best_fixed_cov"] = float(best)
        out["old_gain_rel"] = float((lcov - best) / best) if best > 0 else None
    else:
        out["old_gain_abs"] = out["old_gain_best_fixed_cov"] = out["old_gain_rel"] = None
    return out


def summarize_cell(rows, margins):
    """Per-seed aggregates plus bookkeeping for one (variant, h) cell."""
    g = [r["g"] for r in rows]
    s = aggregate(g)
    certified = [r for r in rows if r["ladder"]["certified"]]
    s["n_ladder_certified"] = len(certified)
    s["n_ladder_nondominated"] = int(sum(bool(r["ladder_nondominated"]) for r in rows))
    s["n_seeds_ladder_strictly_dominates_some_fixed"] = int(
        sum(1 for r in rows if r["fixed_Ms_strictly_dominated_by_ladder"]))
    s["strictly_dominated_count_by_M"] = {
        str(M): int(sum(M in r["fixed_Ms_strictly_dominated_by_ladder"] for r in rows)) for M in FIXED_MS}
    s["n_fixed_certified_by_M"] = {
        str(M): int(sum(r["fixed"][str(M)]["certified"] for r in rows)) for M in FIXED_MS}
    s["n_ladder_test_risk_over_alpha"] = int(sum(1 for r in certified if not r["ladder"]["test_risk_held"]))
    s["mean_alpha"] = float(np.mean([r["alpha"] for r in rows]))
    s["old_aggregate"] = old_aggregate(rows, margins)
    return s


# ---- verification -------------------------------------------------------------------------------
def _num_diff(a, b):
    """Absolute difference; None and NaN count as equal to each other, otherwise inf."""
    na = a is None or (isinstance(a, float) and a != a)
    nb = b is None or (isinstance(b, float) and b != b)
    if na and nb:
        return 0.0
    if na or nb:
        return float("inf")
    return abs(float(a) - float(b))


def verify_old_aggregate(per_h_orig, old):
    """Compare the old-aggregate part of our orig cells with a stored `cc_e2_heterogeneity_<tag>.json`."""
    max_diff, n_vals, mism, count_ok = 0.0, 0, [], True
    old_hs = sorted(old["by_h"], key=float)
    ours = {float(k): v["old_aggregate"] for k, v in per_h_orig.items()}
    for key in old_hs:
        ov = old["by_h"][key]
        h = float(key)
        if h not in ours:
            mism.append(f"h={key} missing in new output")
            count_ok = False
            continue
        nv = ours[h]
        pairs = [("mean_margin", ov["mean_margin"], nv["mean_margin"]),
                 ("ladder.cov", ov["ladder"]["cov"], nv["ladder"]["cov"]),
                 ("ladder.shots", ov["ladder"]["shots"], nv["ladder"]["shots"])]
        for M in FIXED_MS:
            pairs.append((f"M{M}.cov", ov["fixed"][f"M{M}"]["cov"], nv["fixed"][f"M{M}"]["cov"]))
            pairs.append((f"M{M}.shots", ov["fixed"][f"M{M}"]["shots"], nv["fixed"][f"M{M}"]["shots"]))
        for name, a, b in pairs:
            d = _num_diff(a, b)
            n_vals += 1
            max_diff = max(max_diff, d)
            if d > 1e-9:
                mism.append(f"h={key} {name}: old {a} new {b}")
        for name in ("ladder_nondominated_seeds", "seeds_evaluated"):
            n_vals += 1
            if int(ov[name]) != int(nv[name]):
                count_ok = False
                mism.append(f"h={key} {name}: old {ov[name]} new {nv[name]}")
    return {"n_values_compared": n_vals, "n_h_compared": len(old_hs), "max_abs_diff": max_diff,
            "counts_equal": count_ok, "mismatches": mism,
            "pass": bool(max_diff <= 1e-9 and count_ok and not mism)}


def verify_review(tag, per_h_orig):
    ref = REVIEW_REF.get(tag)
    if not ref:
        return None
    rows, ok = {}, True
    for h, (mean_ref, pos_ref) in sorted(ref.items()):
        cell = per_h_orig.get(str(h))
        if cell is None:
            continue
        d = abs(cell["mean_g"] - mean_ref)
        good = bool(d <= REVIEW_TOL and cell["n_g_positive"] == pos_ref)
        ok = ok and good
        rows[str(h)] = {"review_mean_g": mean_ref, "review_n_positive": pos_ref,
                        "mean_g": cell["mean_g"], "n_g_positive": cell["n_g_positive"],
                        "abs_diff_mean": d, "within_1e-3_and_count_equal": good}
    return {"tolerance": REVIEW_TOL, "by_h": rows, "pass": bool(ok)}


def verify_checks(mix_checks, label_checks):
    """(iii): hard share vs h and redrawn-label error rate vs expectation, within Z_LIMIT standard errors."""
    out = {}
    zs = [abs(c["z"]) for c in mix_checks]
    out["mixture_share"] = {"n_comparisons": len(zs), "max_abs_z": max(zs) if zs else None,
                            "n_beyond_4se": int(sum(z > Z_LIMIT for z in zs)),
                            "pass": bool(all(z <= Z_LIMIT for z in zs))}
    zs = [abs(c["z"]) for c in label_checks]
    out["relabel_error_rate"] = ({"n_comparisons": len(zs), "max_abs_z": max(zs),
                                  "n_beyond_4se": int(sum(z > Z_LIMIT for z in zs)),
                                  "pass": bool(all(z <= Z_LIMIT for z in zs))} if zs else None)
    return out


# ---- driver -----------------------------------------------------------------------------------
def seed_files(instances_dir, tag):
    fs = glob.glob(str(Path(instances_dir) / f"cc_{tag}_seed*.npz"))
    return sorted(fs, key=lambda f: int(Path(f).stem.rsplit("seed", 1)[1]))


def process_h(files, h, variants, t_easy, t_hard, alpha_scale, log):
    """All seeds at one h. Returns {variant: [rows]}, margins, mixture checks, label checks."""
    rows = {v: [] for v in variants}
    margins, mix_checks, label_checks = [], [], []
    for f in files:
        d = np.load(f)
        seed = int(d["seed"])
        rmix = np.random.default_rng(MIX_STREAM + seed)
        pd_, hd = mix_checked(d["p_exact_dev"], h, rmix, t_easy, t_hard)
        pc, hc = mix_checked(d["p_exact_cal"], h, rmix, t_easy, t_hard)
        pt, ht = mix_checked(d["p_exact_test"], h, rmix, t_easy, t_hard)
        for name, hm in (("dev", hd), ("cal", hc), ("test", ht)):
            mix_checks.append(dict(share_check(hm, h), seed=seed, h=h, split=name))
        s = np.sort(pt, axis=1)
        margins.append(float((s[:, -1] - s[:, -2]).mean()))
        sim = SeedSim(seed, pc, pt)
        if "orig" in variants:
            yd, yc, yt = (d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int))
            alpha = alpha_scale * float((pd_.argmax(1) != yd).mean())
            rows["orig"].append(sim.run(yc, yt, alpha))
        if "relabel" in variants:
            yd, yc, yt = (redraw_labels(pd_, seed, SPLITS["dev"]), redraw_labels(pc, seed, SPLITS["cal"]),
                          redraw_labels(pt, seed, SPLITS["test"]))
            alpha = alpha_scale * float((pd_.argmax(1) != yd).mean())
            rec = sim.run(yc, yt, alpha)
            rec["label_check"] = {"dev": label_check(pd_, yd), "cal": label_check(pc, yc),
                                  "test": label_check(pt, yt)}
            for name, c in rec["label_check"].items():
                label_checks.append(dict(c, seed=seed, h=h, split=name))
            rows["relabel"].append(rec)
        log(f"  h={h:<4} seed {seed:2d}: " + " | ".join(
            f"{v} g={rows[v][-1]['g']:+.4f} lad="
            + (f"{rows[v][-1]['ladder']['test_cov']:.3f}@{rows[v][-1]['ladder']['test_shots']:.0f}"
               if rows[v][-1]["ladder"]["certified"] else "NOT cert") for v in variants))
    return rows, margins, mix_checks, label_checks


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="model tag; reads results/instances/cc_<tag>_seed*.npz")
    ap.add_argument("--variant", choices=("orig", "relabel", "all"), default="all")
    ap.add_argument("--t-easy", type=float, default=DEFAULT_T_EASY)
    ap.add_argument("--t-hard", type=float, default=DEFAULT_T_HARD)
    ap.add_argument("--h", type=float, nargs="+", default=DEFAULT_H)
    ap.add_argument("--alpha-scale", type=float, default=DEFAULT_ALPHA_SCALE)
    ap.add_argument("--max-seeds", type=int, default=N_SEEDS,
                    help="use only the first n seeds (smoke runs; needs --out)")
    ap.add_argument("--instances-dir", default=None, help="default: results/instances")
    ap.add_argument("--out", default=None, help="default: results/cc_e2r_perseed_<tag>.json")
    ap.add_argument("--ckpt-dir", default=None,
                    help="optional directory (outside results/) for per-h checkpoints so a run can resume")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    default_cfg = (a.t_easy == DEFAULT_T_EASY and a.t_hard == DEFAULT_T_HARD and a.h == DEFAULT_H
                   and a.alpha_scale == DEFAULT_ALPHA_SCALE and a.max_seeds == N_SEEDS)
    if a.out is None and not default_cfg:
        sys.exit("non-default configuration (h, temperatures, alpha scale or seed count) requires --out")
    out_path = Path(a.out) if a.out else RESULTS / f"cc_e2r_perseed_{a.tag}.json"
    if out_path.exists():
        sys.exit(f"refusing to overwrite {out_path}")
    inst = Path(a.instances_dir) if a.instances_dir else RESULTS / "instances"
    files = seed_files(inst, a.tag)
    if a.max_seeds == N_SEEDS:
        assert len(files) == N_SEEDS, f"expected {N_SEEDS} dumps for tag {a.tag}, found {len(files)}"
    else:
        files = files[:a.max_seeds]
    variants = list(VARIANTS) if a.variant == "all" else [a.variant]

    def log(msg):
        print(msg, flush=True)

    log(f"S1 per-seed E2 re-analysis | tag={a.tag} variants={variants} seeds={len(files)} "
        f"T_easy={a.t_easy} T_hard={a.t_hard} alpha={a.alpha_scale}x dev, L_family={E2.L_FAMILY}, "
        f"Bonferroni level={DELTA_FWER / E2.L_FAMILY:.6f}, threads={os.environ.get('OMP_NUM_THREADS')}")

    cfg_hash = hashlib.sha1(json.dumps(
        [a.tag, variants, a.t_easy, a.t_hard, a.alpha_scale, [Path(f).name for f in files],
         [os.path.getsize(f) for f in files]]).encode()).hexdigest()[:12]
    ckpt_dir = Path(a.ckpt_dir) if a.ckpt_dir else None
    if ckpt_dir:
        if RESULTS.resolve() in ckpt_dir.resolve().parents or ckpt_dir.resolve() == RESULTS.resolve():
            sys.exit("checkpoints must not be written under results/")
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    per_seed = {v: {} for v in variants}
    per_h = {v: {} for v in variants}
    mix_checks, label_checks = [], []
    t0 = time.time()
    for h in a.h:
        ck = ckpt_dir / f"ckpt_{a.tag}_{a.variant}_{cfg_hash}_h{h}.json" if ckpt_dir else None
        if ck is not None and ck.exists():
            blob = json.loads(ck.read_text(encoding="utf-8"))
            rows, margins, mc, lc = blob["rows"], blob["margins"], blob["mix_checks"], blob["label_checks"]
            log(f"h={h}: loaded checkpoint {ck.name}")
        else:
            rows, margins, mc, lc = process_h(files, h, variants, a.t_easy, a.t_hard, a.alpha_scale, log)
            if ck is not None:
                ck.write_text(json.dumps({"rows": rows, "margins": margins, "mix_checks": mc,
                                          "label_checks": lc}), encoding="utf-8")
        mix_checks += mc
        label_checks += lc
        for v in variants:
            per_seed[v][str(h)] = rows[v]
            per_h[v][str(h)] = summarize_cell(rows[v], margins)
            c = per_h[v][str(h)]
            log(f"[{v:7s}] h={h:<4} mean g={c['mean_g']:+.4f} CI_t=[{c['ci95_t'][0]:+.4f}, {c['ci95_t'][1]:+.4f}] "
                f"median={c['median_g']:+.4f} pos={c['n_g_positive']}/{c['n_seeds']} p={c['sign_test_p_one_sided']:.4f} "
                f"| ladder {c['old_aggregate']['ladder']['cov']}@{c['old_aggregate']['ladder']['shots']} "
                f"cert {c['n_ladder_certified']} nondom {c['n_ladder_nondominated']}")
        log(f"  h={h} done, elapsed {time.time() - t0:.0f}s")

    verification = verify_checks(mix_checks, label_checks)
    if "orig" in variants:
        oldp = RESULTS / f"cc_e2_heterogeneity_{a.tag}.json"
        if default_cfg and oldp.exists():
            verification["old_aggregate_vs_" + oldp.name] = verify_old_aggregate(per_h["orig"], json.loads(
                oldp.read_text(encoding="utf-8")))
        rv = verify_review(a.tag, per_h["orig"]) if default_cfg else None
        if rv is not None:
            verification["review_values_orig"] = rv
    verification["mixture_share_detail_max"] = (max(mix_checks, key=lambda c: abs(c["z"])) if mix_checks else None)
    if label_checks:
        verification["relabel_detail_max"] = max(label_checks, key=lambda c: abs(c["z"]))

    result = {
        "config": {"tag": a.tag, "plan": PLAN, "variants": variants, "t_easy": a.t_easy, "t_hard": a.t_hard,
                   "h": a.h, "alpha_scale": a.alpha_scale, "L_family": E2.L_FAMILY,
                   "lambda_grid": E2.LAMBDA_GRID.tolist(), "dshot_grid": list(DSHOT_GRID), "delta": DELTA_FWER,
                   "fixed_Ms": FIXED_MS, "n_seeds": len(files),
                   "seeds": [int(np.load(f)["seed"]) for f in files],
                   "streams": {"mixture": f"default_rng({MIX_STREAM} + seed), order dev, cal, test",
                               "cal_shots": "default_rng(1000 + seed), fresh per fixed M and for the ladder",
                               "test_shots": "default_rng(2000 + seed), fresh per fixed M and for the ladder",
                               "relabel": f"default_rng([{RELABEL_STREAM} + seed, split]), split 0 dev, 1 cal, 2 test",
                               "bootstrap": f"fresh default_rng({BOOT_SEED}) per (variant, h) cell, "
                                            f"{N_BOOT} resamples of the seeds"},
                   "gain_definition": "ladder certified: g = cov_lad - max{cov_M: M <= shots_lad, M certified} "
                                      "(empty set -> 0); ladder not certified: g = -max{cov_M: M certified} "
                                      "(0 if none); mean over all seeds (denominator = n_seeds)",
                   "notes": {"relabel": "synthetic labels drawn from the transformed class-1 probability; alpha "
                                        "changes with h; use only for ladder vs fixed at the same h",
                             "old_aggregate": "continuity with cc_e2_heterogeneity_<tag>.json"}},
        "provenance": {"script": Path(__file__).name, "python": platform.python_version(),
                       "numpy": np.__version__, "elapsed_sec": round(time.time() - t0, 1),
                       "omp_num_threads": os.environ.get("OMP_NUM_THREADS")},
        "per_h": per_h,
        "per_seed": per_seed,
        "mixture_checks": mix_checks,
        "label_checks": label_checks,
        "verification": verification,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"\nverification: " + json.dumps({k: (v.get("pass") if isinstance(v, dict) else v)
                                          for k, v in verification.items() if "detail" not in k}))
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
