# -*- coding: utf-8 -*-
"""S10 - validation-quantile ladder certified under the same risk target (descriptive, no judgement).

Plan: docs/03_protocols/06_audit_response_plan_v11.md section 3.3 (approved with the required changes of
docs/05_review/15_fable_audit_plan_v11_v01.md, F3). The validation-quantile ladder is a variant DEFINED BY
THE PLAN: the stopping statistic of AS-VQC (empirical quantiles of validation-split errors) with an
abstention rule, certified by the same LTT. It is not AS-VQC and carries no guarantee of Theorem 1.

Three policy families, each certified on its own comparison grid (E2.LAMBDA_GRID 28 points x 3 slots = 84
configurations, Bonferroni delta/84 via the unmodified `cc_e2_heterogeneity.certify`, alpha = 0.8 x dev error,
largest calibration acceptance, ties to the first configuration in E2's loop order). All three read the SAME
calibration and test trajectories: `E2.ladder_sim(p_cal, default_rng(1000+seed))` and
`E2.ladder_sim(p_test, default_rng(2000+seed))` (cumulative counts at 64, 128, 256, 512, 1024).

  VQ  validation-quantile ladder. Stages 128, 256, 512, 1024 (the 64 count is not read). Width m_S(beta) =
      beta-quantile (numpy default) over (dev input i, replicate r) of |k/S - p_1|, R = 20 replicates,
      cumulative replicate trajectories 128 -> 256 -> 512 -> 1024 drawn from ONE default_rng(4000+seed)
      (the first three increments are exactly `cc_a4_baselines.asvqc_validation_errors`; the fourth
      increment of 512 shots continues the same generator). At stage S with p_hat = k/S:
        lower margin max(2(|p_hat - 1/2| - m_S), 0) > lambda      -> accept, label 1{p_hat >= 1/2}
        upper margin 2(|p_hat - 1/2| + m_S) < lambda               -> defer and stop
        otherwise                                                  -> next stage
      unresolved after 1024 shots -> defer (1024 shots). beta 0.90, 0.95, 0.99 occupy the delta_shot slots
      0.10, 0.05, 0.01 of the comparison grid.
  CP4 (ga) CP ladder on the same four stages: `cc_a4_baselines.cp_ladder(stream, (128, 256, 512, 1024), ...)`,
      per-stage level delta_shot/4.
  CPM (na) the manuscript CP ladder (64..1024, delta_shot/5): `E2.ladder_decide`; its record must equal
      `cc_a2_real_task_gain.analyze_seed(d)["ladder"]` exactly (same process) and, within 1e-12, the stored
      A2 result (main tags) or `cc_s6_early_deferral_<tag>.json` per_seed[].policies.E (confirmation tags).

Regression checks (any failure aborts without output): CPM equals analyze_seed exactly and the stored file
within 1e-12; the 128/256/512 widths equal `cc_a4_baselines.asvqc_margins(p_dev[:, 1], 20,
default_rng(4000+seed))` exactly.

Per seed and family: certification, deployed configuration, test coverage, test risk, mean test shots
(`cc_s6_early_deferral.deploy_record`), the fraction of test inputs stopped before the last stage, and
faithfulness on accepted test inputs in terms of the event of Theorem 1: (i) infinite-shot margin
|2 p_1 - 1| <= lambda (the deployed lambda), (ii) label != 1{p_1 >= 1/2}, (iii) (i) or (ii).
Paired differences VQ - CP4 (coverage, shots) on seeds where both are certified (mean, two-sided 95% t
interval, df n-1); all-seed means with an uncertified family's coverage set to 0; dominance per seed
(E2.dominated, three ways) on seeds where both are certified.

Usage: python scripts/20_analysis/cc_s10_vq_ladder.py --tag sb_ts [--log results/log_s10_vq_ladder_sb_ts.txt]
Refuses to overwrite its output (use --label for a new name). CPU only, one thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse          # noqa: E402
import hashlib           # noqa: E402
import json              # noqa: E402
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
import cc_a2_real_task_gain as A2                       # noqa: E402
import cc_a4_baselines as A4                            # noqa: E402
import cc_e2_heterogeneity as E2                        # noqa: E402
import cc_s6_early_deferral as S6                       # noqa: E402
from cc_risk_control import STAGES, MMAX               # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v11.md section 3.3 (S10)"
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
VQ_STAGES = (128, 256, 512, 1024)
CP4_STAGES = tuple(int(s) for s in A4.AS_STAGES)        # (128, 256, 512, 1024)
R_VAL = 20
SEED_VAL = 4000
BETAS = (0.90, 0.95, 0.99)
BETA_OF_SLOT = {0.10: 0.90, 0.05: 0.95, 0.01: 0.99}     # beta takes the delta_shot slot of the grid
FAMILIES = ("VQ", "CP4", "CPM")
FAMILY_NAMES = {"VQ": "validation-quantile ladder (stages 128..1024, widths from dev, R=20)",
                "CP4": "(ga) CP ladder on the same four stages, per-stage level delta_shot/4",
                "CPM": "(na) manuscript CP ladder, stages 64..1024, per-stage level delta_shot/5"}
STORED_TOL = 1e-12
LADDER_KEYS = S6.LADDER_KEYS
MODULES = ("cc_s10_vq_ladder.py", "cc_s6_early_deferral.py", "cc_e2_heterogeneity.py", "cc_risk_control.py",
           "cc_a2_real_task_gain.py", "cc_a4_baselines.py", "cc_e1_joint_grid.py", "cc_a1_fixed_sequence.py",
           "cc_a3_readout_noise.py")
TRAJ_INDEX = {int(S): i for i, S in enumerate(STAGES)}
assert VQ_STAGES[-1] == MMAX and CP4_STAGES == VQ_STAGES
assert sorted(BETA_OF_SLOT) == sorted(float(x) for x in E2.DSHOT_GRID)


# ------------------------------------------------------------------------------------- widths
def vq_validation_errors(p1_val, R, rng):
    """|k/S - p_1| for S in 128, 256, 512, 1024 over (replicate, dev input).

    Same loop as `cc_a4_baselines.asvqc_validation_errors` (binomial arrays of shape (R, n), increments
    128, 128, 256), continued with a fourth increment of 512 shots from the same generator.
    """
    p1 = np.asarray(p1_val, float)
    k = np.zeros((R, len(p1)))
    prev, errs = 0, {}
    for S in VQ_STAGES:
        k = k + rng.binomial(S - prev, np.broadcast_to(p1, (R, len(p1))))
        errs[S] = np.abs(k / S - p1[None, :]).ravel()
        prev = S
    return errs


def vq_margins(p1_val, R, rng, betas=BETAS):
    """m_S(beta): numpy-default beta-quantile of the errors at each stage (as `asvqc_margins`)."""
    errs = vq_validation_errors(p1_val, R, rng)
    return {float(b): {int(S): float(np.quantile(errs[S], b)) for S in VQ_STAGES} for b in betas}


# ------------------------------------------------------------------------------------- decision rules
def vq_decide(traj, lam, m_b):
    """Validation-quantile ladder on the shared trajectory (counts at 64..1024; 64 is not read).

    m_b: {stage: width}. Returns accept, label (defined on accepted inputs), shots."""
    n = len(traj[0])
    acc = np.zeros(n, bool)
    pred = np.zeros(n, np.int8)
    shots = np.full(n, float(MMAX))
    done = np.zeros(n, bool)
    for S in VQ_STAGES:
        k = np.asarray(traj[TRAJ_INDEX[S]], float)
        ph = k / S
        dev = np.abs(ph - 0.5)
        lower = np.maximum(2.0 * (dev - m_b[S]), 0.0)
        upper = 2.0 * (dev + m_b[S])
        a = (~done) & (lower > lam)
        d = (~done) & (upper < lam) & (~a)
        if a.any():
            acc[a] = True
            pred[a] = (ph[a] >= 0.5).astype(np.int8)
        stop = a | d
        shots[stop] = float(S)
        done |= stop
    return acc, pred, shots


def cp4_decide(stream, lam, dsh):
    """(ga): `cc_a4_baselines.cp_ladder` on the stages 128..1024 (eta = dsh/4)."""
    acc, pred, shots, _ = A4.cp_ladder(stream, CP4_STAGES, lam, dsh)
    return acc, pred, shots


def cpm_decide(traj, lam, dsh):
    """(na): the manuscript ladder, unmodified."""
    return E2.ladder_decide(traj, lam, dsh)


# ------------------------------------------------------------------------------------- measures
def faithfulness(acc, pred, p1, lam):
    """Accepted test inputs: (i) |2p_1 - 1| <= lam, (ii) label != 1{p_1 >= 1/2}, (iii) (i) or (ii)."""
    acc = np.asarray(acc, bool)
    n = int(acc.sum())
    p1 = np.asarray(p1, float)
    i_ = acc & (np.abs(2.0 * p1 - 1.0) <= lam)
    ii_ = acc & (np.asarray(pred).astype(int) != (p1 >= 0.5).astype(int))
    iii_ = i_ | ii_
    out = {"n_accepted": n, "n_i": int(i_.sum()), "n_ii": int(ii_.sum()), "n_iii": int(iii_.sum())}
    for key in ("i", "ii", "iii"):
        out[f"rate_{key}"] = (out[f"n_{key}"] / n) if n else None
    return out


def family_record(b, decide_test, yt, p1t, alpha, slot_name="dshot"):
    """Certification result b (E2.certify) -> deployment record on the test trajectory."""
    rec = {"certified": b is not None}
    if b is None:
        return rec
    ac, pr, sh = decide_test(b[1], b[2])
    rec.update({"lambda": float(b[1]), slot_name: float(b[2]), "cal_accepted": int(b[0])})
    rec.update(S6.deploy_record(ac, pr, sh, yt, alpha))
    rec["frac_stopped_before_last_stage"] = float((sh < MMAX).mean())
    rec["faithfulness"] = faithfulness(ac, pr, p1t, float(b[1]))
    return rec


def manuscript_family(d, trc, trt, alpha):
    """CPM on the shared trajectories (the E path of S6)."""
    yc, yt = np.asarray(d["y_cal"]).astype(int), np.asarray(d["y_test"]).astype(int)
    p1t = np.asarray(d["p_exact_test"], float)[:, 1]
    b = E2.certify(lambda lam, dsh: cpm_decide(trc, lam, dsh)[:2], yc, alpha)
    return family_record(b, lambda lam, dsh: cpm_decide(trt, lam, dsh), yt, p1t, alpha)


def analyse_seed(d) -> dict:
    seed = int(d["seed"])
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yc, yt = np.asarray(d["y_cal"]).astype(int), np.asarray(d["y_test"]).astype(int)
    p1t = pt[:, 1].astype(float)
    a2 = A2.analyze_seed(d)
    alpha = float(a2["alpha"])                       # 0.8 x dev error, as analyze_seed computes it
    trc = E2.ladder_sim(pc, np.random.default_rng(1000 + seed))
    trt = E2.ladder_sim(pt, np.random.default_rng(2000 + seed))

    # widths from the dev split and the 4000+seed stream; regression against A4 (128, 256, 512)
    p_dev1 = np.asarray(d["p_exact_dev"])[:, 1]
    mg = vq_margins(p_dev1, R_VAL, np.random.default_rng(SEED_VAL + seed))
    a4m = A4.asvqc_margins(p_dev1, R_VAL, np.random.default_rng(SEED_VAL + seed))
    for b_ in BETAS:
        for S in A4.AS_MARGIN_STAGES:
            if mg[float(b_)][int(S)] != a4m[float(b_)][int(S)]:
                raise SystemExit(f"seed {seed}: width beta={b_} S={S} differs from cc_a4_baselines.asvqc_margins")

    fam = {}
    b = E2.certify(lambda lam, dsh: vq_decide(trc, lam, mg[BETA_OF_SLOT[dsh]])[:2], yc, alpha)
    fam["VQ"] = family_record(b, lambda lam, dsh: vq_decide(trt, lam, mg[BETA_OF_SLOT[dsh]]), yt, p1t, alpha,
                              slot_name="dshot_slot")
    if fam["VQ"]["certified"]:
        fam["VQ"]["beta"] = BETA_OF_SLOT[fam["VQ"]["dshot_slot"]]
    sc, st = A4.ShotStream(trc), A4.ShotStream(trt)
    b = E2.certify(lambda lam, dsh: cp4_decide(sc, lam, dsh)[:2], yc, alpha)
    fam["CP4"] = family_record(b, lambda lam, dsh: cp4_decide(st, lam, dsh), yt, p1t, alpha)
    fam["CPM"] = manuscript_family(d, trc, trt, alpha)

    mine = {k: fam["CPM"][k] for k in LADDER_KEYS if k in fam["CPM"]}
    if mine != a2["ladder"]:
        raise SystemExit(f"seed {seed}: CPM record differs from analyze_seed(d)['ladder']: {mine} vs {a2['ladder']}")

    V, C = fam["VQ"], fam["CP4"]
    both = V["certified"] and C["certified"]
    paired = None
    if both:
        if E2.dominated(V["test_cov"], V["test_shots"], [(C["test_cov"], C["test_shots"])]):
            dom = "CP4_dominates"
        elif E2.dominated(C["test_cov"], C["test_shots"], [(V["test_cov"], V["test_shots"])]):
            dom = "VQ_dominates"
        else:
            dom = "neither"
        paired = {"cov_diff": float(V["test_cov"] - C["test_cov"]),
                  "shots_diff": float(V["test_shots"] - C["test_shots"]), "dominance": dom}
    cov0 = {F: (fam[F]["test_cov"] if fam[F]["certified"] else 0.0) for F in FAMILIES}
    return {"seed": seed, "alpha": alpha,
            "widths": {str(b_): {str(S): v for S, v in mm.items()} for b_, mm in mg.items()},
            "families": fam, "paired_VQ_minus_CP4": paired,
            "cov_uncertified_as_0": cov0,
            "cov_diff_VQ_minus_CP4_uncertified_as_0": float(cov0["VQ"] - cov0["CP4"])}


# ------------------------------------------------------------------------------------- summary
def _ti(x):
    x = list(x)
    if not x:
        return None
    return {**S6.t_interval(x), **S6.describe(x), "n": len(x)}


def wording_branch(cov_ci, sh_ci):
    """Plan 3.3 wording rule on the paired VQ - CP4 intervals (coverage, shots)."""
    if cov_ci is None or sh_ci is None:
        return "no_interval (fewer than 2 seeds with both families certified)"
    cl, ch = cov_ci
    sl, sh = sh_ci
    cov_ex = cl > 0 or ch < 0
    sh_ex = sl > 0 or sh < 0
    if cl > 0 and sh < 0:
        return "VQ_better (coverage interval above 0 and shot interval below 0)"
    if ch < 0 and sl > 0:
        return "CP_better (coverage interval below 0 and shot interval above 0)"
    if cov_ex != sh_ex:
        return "trade_off (only one interval excludes 0)"
    if cov_ex and sh_ex:
        return "trade_off (both intervals exclude 0, directions mixed)"
    return "not_covered_by_plan (both intervals contain 0)"


def family_summary(rows, F):
    recs = [r["families"][F] for r in rows if r["families"][F]["certified"]]
    out = {"n_certified": len(recs), "n_seeds": len(rows),
           "test_cov_certified": _ti([x["test_cov"] for x in recs]),
           "test_shots_certified": _ti([x["test_shots"] for x in recs]),
           "test_risk_certified": _ti([x["test_risk"] for x in recs]),
           "deployments_risk_over_alpha": int(sum(1 for x in recs if not x["test_risk_held"])),
           "seeds_risk_over_alpha": [r["seed"] for r in rows if r["families"][F]["certified"]
                                     and not r["families"][F]["test_risk_held"]],
           "frac_stopped_before_last_stage": _ti([x["frac_stopped_before_last_stage"] for x in recs]),
           "test_cov_all_seeds_uncertified_as_0": _ti([r["cov_uncertified_as_0"][F] for r in rows])}
    slot = "dshot_slot" if F == "VQ" else "dshot"
    cnt = {}
    for x in recs:
        cnt[str(x[slot])] = cnt.get(str(x[slot]), 0) + 1
    out["deployed_slot_counts"] = cnt
    with_acc = [x for x in recs if x["faithfulness"]["n_accepted"] > 0]
    out["faithfulness_seed_mean"] = {k: _ti([x["faithfulness"][f"rate_{k}"] for x in with_acc])
                                     for k in ("i", "ii", "iii")}
    n_acc = sum(x["faithfulness"]["n_accepted"] for x in recs)
    out["faithfulness_pooled"] = {"n_accepted": int(n_acc),
                                  **{f"rate_{k}": (sum(x["faithfulness"][f"n_{k}"] for x in recs) / n_acc
                                                   if n_acc else None) for k in ("i", "ii", "iii")}}
    return out


def summarise(rows) -> dict:
    out = {"n_seeds": len(rows), "families": {F: family_summary(rows, F) for F in FAMILIES}}
    pr = [r["paired_VQ_minus_CP4"] for r in rows if r["paired_VQ_minus_CP4"] is not None]
    cov = _ti([p["cov_diff"] for p in pr])
    sh = _ti([p["shots_diff"] for p in pr])
    dom = {"VQ_dominates": 0, "CP4_dominates": 0, "neither": 0}
    for p in pr:
        dom[p["dominance"]] += 1
    cases = {"VQ_only_certified": [], "CP4_only_certified": [], "neither_certified": []}
    for r in rows:
        v, c = r["families"]["VQ"]["certified"], r["families"]["CP4"]["certified"]
        if v and not c:
            cases["VQ_only_certified"].append(r["seed"])
        elif c and not v:
            cases["CP4_only_certified"].append(r["seed"])
        elif not v and not c:
            cases["neither_certified"].append(r["seed"])
    out["paired_VQ_minus_CP4"] = {
        "n_seeds_both_certified": len(pr), "cov_diff": cov, "shots_diff": sh,
        "dominance_counts_both_certified": dom,
        "dominance_seeds": {k: [r["seed"] for r in rows if r["paired_VQ_minus_CP4"] is not None
                                and r["paired_VQ_minus_CP4"]["dominance"] == k] for k in dom},
        "seeds_not_both_certified": cases,
        "cov_diff_all_seeds_uncertified_as_0": _ti([r["cov_diff_VQ_minus_CP4_uncertified_as_0"] for r in rows])}
    cov_ci = cov["ci95_t"] if cov else None
    sh_ci = sh["ci95_t"] if sh else None
    fs = out["families"]
    out["wording_rule"] = {
        "branch": wording_branch(cov_ci, sh_ci),
        "cov_diff_mean": cov["mean"] if cov else None, "cov_diff_ci95_t": cov_ci,
        "shots_diff_mean": sh["mean"] if sh else None, "shots_diff_ci95_t": sh_ci,
        "n_seeds_both_certified": len(pr), "dominance_counts": dom,
        "faithfulness_iii_seed_mean": {F: (fs[F]["faithfulness_seed_mean"]["iii"] or {}).get("mean")
                                       for F in ("VQ", "CP4")},
        "faithfulness_iii_pooled": {F: fs[F]["faithfulness_pooled"]["rate_iii"] for F in ("VQ", "CP4")},
        "rule": "VQ_better only if the coverage-difference interval is above 0 and the shot-difference interval "
                "below 0; CP_better only for the reverse; if only one interval excludes 0 or the directions are "
                "mixed: coverage and shots trade off, with the dominance seed counts (plan 3.3)."}
    return out


# ------------------------------------------------------------------------------------- checks
def check_stored(rows, stored_path: Path, kind: str) -> float:
    """CPM against the stored A2 ladder records (kind 'a2') or S6 policies.E (kind 's6'), within 1e-12."""
    data = json.loads(stored_path.read_text(encoding="utf-8"))["per_seed"]
    st = {int(r["seed"]): (r["ladder"] if kind == "a2" else r["policies"]["E"]) for r in data}
    worst = 0.0
    for r in rows:
        if r["seed"] not in st:
            raise SystemExit(f"seed {r['seed']} missing in {stored_path.name}")
        a, b = r["families"]["CPM"], st[r["seed"]]
        if a["certified"] != b["certified"]:
            raise SystemExit(f"seed {r['seed']}: certified flag differs from {stored_path.name}")
        for k in LADDER_KEYS:
            if k not in b:
                continue
            if isinstance(b[k], bool) or k == "cal_accepted":
                if a[k] != b[k]:
                    raise SystemExit(f"seed {r['seed']}: {k} differs from {stored_path.name}")
            else:
                worst = max(worst, abs(float(a[k]) - float(b[k])))
    if worst > STORED_TOL:
        raise SystemExit(f"CPM differs from {stored_path.name} by {worst:.3e} > {STORED_TOL}")
    return worst


# ------------------------------------------------------------------------------------- driver
def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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


def build_parser():
    ap = argparse.ArgumentParser(description="S10: validation-quantile ladder vs CP ladders (descriptive)")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--label", default=None, help="re-run after an output exists: writes ..._<tag>_<label>.json")
    ap.add_argument("--results-dir", default=str(RESULTS), help="where dumps and stored comparison files are read")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--log", default=None, help="append console output to this file (UTF-8)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tee = None
    if a.log:
        tee = _Tee(Path(a.log))
        sys.stdout = tee
    try:
        return _run(a)
    finally:
        if tee is not None:
            sys.stdout = tee.out
            tee.f.close()


def _run(a):
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    rd, od = Path(a.results_dir), Path(a.out_dir)
    out_path = od / (f"cc_s10_vq_ladder_{a.tag}" + (f"_{a.label}" if a.label else "") + ".json")
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    files = S6.seed_files(rd / "instances", a.tag)
    if sorted(files) != TAG_SEEDS[a.tag]:
        raise SystemExit(f"REFUSED: dump seeds {sorted(files)} differ from the plan {TAG_SEEDS[a.tag]}")
    cf = a.tag.endswith("_cf")
    stored = rd / (f"cc_s6_early_deferral_{a.tag}.json" if cf else f"cc_a2_real_task_gain_{a.tag}.json")
    if not stored.exists():
        raise SystemExit(f"REFUSED: stored comparison file {stored} missing")
    t0 = time.time()
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] S10 [{a.tag}] seeds {TAG_SEEDS[a.tag][0]}..{TAG_SEEDS[a.tag][-1]} "
          f"threads={os.environ.get('OMP_NUM_THREADS')} stored={stored.name}", flush=True)
    rows = []
    for s in TAG_SEEDS[a.tag]:
        d = np.load(files[s])
        if int(d["seed"]) != s:
            raise SystemExit(f"seed field {int(d['seed'])} differs from file name {files[s].name}")
        rows.append(analyse_seed(d))
        print(f"  seed {s:2d} done ({time.time() - t0:.0f} s)", flush=True)
    worst = check_stored(rows, stored, "s6" if cf else "a2")
    print(f"  regression: CPM == analyze_seed ladder (exact, every seed); CPM vs {stored.name}: max abs diff "
          f"{worst:.3e} <= {STORED_TOL}; widths 128/256/512 == asvqc_margins (exact, every seed)", flush=True)
    out = {"config": {"tag": a.tag, "plan": PLAN,
                      "role": ("confirmation seeds, descriptive values only (opened before in S3 and S6)" if cf
                               else "main seeds, descriptive values"),
                      "seeds": TAG_SEEDS[a.tag], "families": FAMILY_NAMES,
                      "lambda_grid": [float(x) for x in E2.LAMBDA_GRID],
                      "slot_grid": [float(x) for x in E2.DSHOT_GRID], "beta_of_slot": {str(k): v for k, v in
                                                                                       BETA_OF_SLOT.items()},
                      "L_family": E2.L_FAMILY, "delta": float(E2.DELTA_FWER), "alpha_scale": A2.ALPHA_SCALE,
                      "vq_stages": list(VQ_STAGES), "cp4_stages": list(CP4_STAGES), "R": R_VAL,
                      "streams": {"cal": "E2.ladder_sim(p_cal, default_rng(1000+seed)), shared by VQ, CP4, CPM",
                                  "test": "E2.ladder_sim(p_test, default_rng(2000+seed)), shared by VQ, CP4, CPM",
                                  "widths": "default_rng(4000+seed): increments 128, 128, 256 as "
                                            "asvqc_validation_errors, then 512 from the same generator"},
                      "tie_rule": "largest calibration acceptance; ties to the first configuration in E2.certify's "
                                  "loop order (slot 0.01 / beta 0.99 first, then lambda ascending)",
                      "faithfulness": {"i": "accepted test inputs with |2 p_1 - 1| <= deployed lambda",
                                       "ii": "accepted test inputs whose label differs from 1{p_1 >= 1/2}",
                                       "iii": "(i) or (ii)",
                                       "seed_mean": "mean over certified seeds with at least one acceptance",
                                       "pooled": "sum of counts over certified seeds / sum of acceptances"},
                      "paired": "VQ - CP4 on seeds where both are certified; all-seed coverage difference with an "
                                "uncertified family's coverage set to 0",
                      "dominance": "E2.dominated on (test coverage, mean test shots), seeds where both certified",
                      "caveats": ["the validation-quantile ladder has no guarantee of Theorem 1",
                                  "beta is a per-stage quantile level over dev inputs and replicates, without a union "
                                  "bound over stages; its nominal level is not the per-input all-stage level "
                                  "1 - delta_shot of the CP ladders (the beta / delta_shot pairing is a label)",
                                  "widths are estimated from exact dev probabilities, which a device does not give",
                                  "per-family comparison grids, not part of the deployment certification"]},
           "provenance": {"script_and_modules_sha256": {m: sha256_file(HERE / m) for m in MODULES},
                          "dumps_sha256": {files[s].name: sha256_file(files[s]) for s in TAG_SEEDS[a.tag]},
                          "stored_comparison_file": {stored.name: sha256_file(stored)},
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "omp_num_threads": os.environ.get("OMP_NUM_THREADS")},
           "checks": {"CPM_equals_analyze_seed_ladder_in_process": "exact, every seed (run aborts otherwise)",
                      "CPM_vs_stored": {"file": stored.name, "kind": "per_seed[].policies.E" if cf
                                        else "per_seed[].ladder", "max_abs_diff": worst, "tolerance": STORED_TOL},
                      "widths_128_256_512_equal_asvqc_margins": "exact, every seed (run aborts otherwise)"},
           "summary": summarise(rows), "per_seed": rows}
    if out_path.exists():
        raise SystemExit(f"REFUSED: output {out_path} already exists")
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] wrote {out_path} ({time.time() - t0:.0f} s)", flush=True)
    return out


if __name__ == "__main__":
    main()
