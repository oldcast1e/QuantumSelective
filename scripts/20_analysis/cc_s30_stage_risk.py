# -*- coding: utf-8 -*-
"""S30 - selective risk of the ladder split by the stage at which it stopped (descriptive diagnostic).

Plan:  docs/03_protocols/06_audit_response_plan_v15.md section 2 (final; its SHA-256 is checked at every run and the run is
       refused when it differs)
Audit: docs/05_review/31_fable_audit_plan_v15.md (required changes R4 to R6, R14; implementer traps 17 to 21)

The certificate targets the overall selective risk. This analysis reports, for the inputs the ladder accepts, the share accepted
at each stage and the error rate at each stage.

Target configurations:
  (ga) the ladder certified on the comparison grid alone (28 lambda x 3 delta_shot, Bonferroni delta/84), redone with
       `cc_s11_fine_fixed.ladder_record` and checked against the stored results/cc_s11_fine_fixed_<tag>.json per_seed[].ladder.
       Test record E2.ladder_sim(p_test, default_rng(2000 + seed)), decisions E2.ladder_decide. Seeds whose ladder is not
       certified are left out of the table and counted.
  (na) the joint-grid deployments (stored results/cc_s8_fs_levels_<tag>.json per_seed[].procedures.fs_d54.by_budget) whose policy
       is the ladder, separately for B in {256, 512, 1024}. Test decisions A1.ladder_decide(A1.ladder_sim(p_test,
       default_rng(2000 + seed)), lambda, delta_shot); test coverage, test risk and test mean shots must equal the stored
       by_budget values exactly. A (tag, B) without a ladder deployment is "not applicable".
Per stage s in {1, ..., 5} (stage from the shots returned by the ladder: 64 -> 1, ..., 1024 -> 5): n_acc(s) inputs accepted at s,
  n_err(s) of them with a predicted label different from the true label, n_def(s) inputs deferred at s (inputs unresolved after
  the last stage are in n_def(5), together with the inputs deferred by the rule at the last stage; the shots cannot separate them).
Statistics per tag: pooled counts over the seeds of the table; share n_acc(s) / sum n_acc; pooled error rate n_err(s) / n_acc(s)
  with a Clopper-Pearson 95% interval (descriptive: classifiers and thresholds differ between seeds and the test splits overlap);
  (ga) only: the mean of the per-seed stage error rates over the seeds with at least 30 inputs accepted at that stage, with the
  number of seeds and the mean alpha of the same seeds ("no value" when no seed qualifies). The overall selective risk is reported
  with them. Reference targets: abar = simple mean of alpha over the seeds of the table; abar_w(s) = mean of alpha weighted by the
  seed's n_acc(s); the pooled error rate of a stage with n_acc(s) = 0 is not defined.
Condition of plan section 5 (evaluated from integer counts with exact rational arithmetic on the stored float alphas): on both
  main tags, table (ga) has n_acc(s) > 0 at all five stages and every pooled error rate <= min(abar, abar_w(s)), and table (na)
  at B = 256 has every pooled error rate of a stage with accepted inputs <= the same criterion of that table.

Regression (any difference stops the run without output): lambda, delta_shot, calibration acceptance and the other S11 ladder keys
  equal the stored S11 record (1e-12); per seed sum n_acc / n_test, sum n_err / sum n_acc (0 without acceptance) and the test
  mean shots equal the stored S11 test_cov, test_risk, test_shots within 1e-12; n_acc(s) and n_def(s) equal the stored
  results/cc_s6_early_deferral_<tag>.json per_seed[].policies.E.stop_stage_accepted / stop_stage_not_accepted as integers;
  the stage sums equal the test split size; alpha equals the stored S8, S11 and S6 values; (na) the redrawn values equal the
  stored fs_d54 by_budget exactly.

Usage:  python scripts/20_analysis/cc_s30_stage_risk.py --tag q12_ts [--workers 2] [--checks-only] [--label X]
Tag registration lives in TAG_SEEDS and DATASET so that a thin runner (run_s29_s31.py) adds the third dataset before main().
Outputs are created exclusively and never overwritten. CPU only (numpy / scipy), one BLAS thread per process.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.stats import beta as _beta  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_e2_heterogeneity as E2  # noqa: E402  (frozen)
import cc_s11_fine_fixed as S11  # noqa: E402  (ladder_record, compare_record, LADDER_KEYS)
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file, run_tasks)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive)

PLAN = "docs/03_protocols/06_audit_response_plan_v15.md section 2 (S30)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v15.md"
PLAN_SHA256 = "e7df56e7a9242bbbd05deffc5569f7db2efdfa3bb765d5dcf399729e401cc4b3"
AUDIT_REL = "docs/05_review/31_fable_audit_plan_v15.md"
AUDIT_SHA256 = "20c6987873befc5015f0a252201b3d663ccc7e697a199344a707b90bd4d95da1"

# ---- tag registration (a thin runner may add entries; nothing else needs to change) -----------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb"}
MAIN_TAGS = ("q12_ts", "sb_ts")

# ---- fixed definitions (plan section 2) -------------------------------------------------------------------------------
STAGES = [int(s) for s in A1.STAGES]                   # 64, 128, 256, 512, 1024
N_STAGES = len(STAGES)
JOINT_BUDGETS = (256, 512, 1024)
CONDITION_BUDGET = 256
MIN_ACCEPTED_FOR_SEED_MEAN = 30
TOL = 1e-12
KEY = "-"
SENTENCE = ("On the main seeds of credit card and Spambase, the pooled error rate of the inputs that the ladder accepts is at or "
            "below the mean target at each of the five stages for the configuration certified on the comparison grid, and at "
            "every stage with accepted inputs for the joint-grid deployments at $B{=}256$.")
assert STAGES == [64, 128, 256, 512, 1024]


# ------------------------------------------------------------------------------------- pure helpers
def stage_index(shots) -> np.ndarray:
    """Stage of every input from the ladder's shots: np.searchsorted(STAGES, shots) + 1 (64 -> 1, ..., 1024 -> 5)."""
    sh = np.asarray(shots, dtype=float)
    if not np.isin(sh, STAGES).all():
        raise SystemExit("internal: ladder shots outside the stage set")
    return np.searchsorted(np.asarray(STAGES, dtype=float), sh) + 1


def stage_counts(acc, pred, shots, y) -> dict:
    """n_acc(s), n_err(s), n_def(s) for s = 1..5 (lists, stage order)."""
    acc = np.asarray(acc, dtype=bool)
    y = np.asarray(y).astype(int)
    st = stage_index(shots)
    wrong = acc & (np.asarray(pred).astype(int) != y)
    return {"n_acc": [int((acc & (st == s)).sum()) for s in range(1, N_STAGES + 1)],
            "n_err": [int((wrong & (st == s)).sum()) for s in range(1, N_STAGES + 1)],
            "n_def": [int((~acc & (st == s)).sum()) for s in range(1, N_STAGES + 1)]}


def cp95(x: int, n: int):
    """Two-sided Clopper-Pearson 95% interval for x successes in n trials (None when n = 0)."""
    if n == 0:
        return None
    lo = 0.0 if x == 0 else float(_beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(_beta.ppf(0.975, x + 1, n - x))
    return [lo, hi]


def pooled_block(entries: list, seed_means: bool) -> dict:
    """Pooled table of one target over entries [{"seed", "alpha", "counts"}]. The comparison with the reference targets is made
    with exact rational arithmetic (Fraction of the stored float alphas and of the integer counts)."""
    if not entries:
        return {"status": "not applicable: no ladder deployment", "n_seeds": 0, "seeds": []}
    N = len(entries)
    alphas = [float(e["alpha"]) for e in entries]
    abar_q = sum((Fraction(a) for a in alphas), Fraction(0)) / N
    tot = {k: [int(sum(e["counts"][k][s] for e in entries)) for s in range(N_STAGES)] for k in ("n_acc", "n_err", "n_def")}
    n_acc_all = int(sum(tot["n_acc"]))
    n_err_all = int(sum(tot["n_err"]))
    stages = []
    for s in range(N_STAGES):
        na, ne = tot["n_acc"][s], tot["n_err"][s]
        rec = {"stage": s + 1, "shots": STAGES[s], "n_acc": na, "n_err": ne, "n_def": tot["n_def"][s],
               "share_of_accepted": (na / n_acc_all) if n_acc_all else None,
               "pooled_error_rate": (ne / na) if na else None, "cp95_descriptive": cp95(ne, na)}
        if na:
            abw_q = sum((e["counts"]["n_acc"][s] * Fraction(float(e["alpha"])) for e in entries), Fraction(0)) / na
            crit_q = min(abar_q, abw_q)
            rec.update({"alpha_mean_weighted_by_n_acc": float(abw_q), "criterion_min_alpha_mean": float(crit_q),
                        "pooled_rate_le_criterion_exact": bool(Fraction(ne, na) <= crit_q),
                        "exact_comparison": {"n_err": ne, "n_acc": na, "alpha_mean": str(abar_q),
                                             "alpha_mean_weighted": str(abw_q)}})
        else:
            rec.update({"alpha_mean_weighted_by_n_acc": None, "criterion_min_alpha_mean": None,
                        "pooled_rate_le_criterion_exact": None})
        if seed_means:
            q = [e for e in entries if e["counts"]["n_acc"][s] >= MIN_ACCEPTED_FOR_SEED_MEAN]
            if q:
                rates = [e["counts"]["n_err"][s] / e["counts"]["n_acc"][s] for e in q]
                rec["seed_mean_ge30"] = {"n_seeds": len(q), "seeds": [e["seed"] for e in q],
                                         "mean_error_rate": float(np.mean(rates)),
                                         "mean_alpha_same_seeds": float(np.mean([float(e["alpha"]) for e in q]))}
            else:
                rec["seed_mean_ge30"] = {"n_seeds": 0, "seeds": [], "mean_error_rate": None, "mean_alpha_same_seeds": None,
                                         "status": "no value: no seed with at least 30 inputs accepted at this stage"}
        stages.append(rec)
    risks = [e["test_risk"] for e in entries if e.get("test_risk") is not None]
    return {"status": "computed", "n_seeds": N, "seeds": [e["seed"] for e in entries], "alpha_mean": float(abar_q),
            "alpha_mean_exact": str(abar_q), "n_test_total": int(sum(tot["n_acc"]) + sum(tot["n_def"])),
            "n_acc_total": n_acc_all, "n_err_total": n_err_all,
            "overall_pooled_selective_risk": (n_err_all / n_acc_all) if n_acc_all else None,
            "overall_cp95_descriptive": cp95(n_err_all, n_acc_all),
            "overall_seed_mean_test_risk": float(np.mean(risks)) if risks else None, "stages": stages}


def condition_component(ga: dict, na256: dict) -> dict:
    """The part of the plan section 5 condition that one tag contributes."""
    ga_ok = bool(ga.get("status") == "computed" and all(st["n_acc"] > 0 and st["pooled_rate_le_criterion_exact"]
                                                        for st in ga["stages"]))
    if na256.get("status") == "computed":
        na_ok = bool(all(st["pooled_rate_le_criterion_exact"] for st in na256["stages"] if st["n_acc"] > 0))
        na_note = "computed"
    else:
        na_ok = True
        na_note = "not applicable (no ladder deployment at B = 256): no stage with accepted inputs, vacuously true"
    return {"ga_all_five_stages_accepted_and_at_or_below": ga_ok, "na_B256_every_accepting_stage_at_or_below": na_ok,
            "na_B256_status": na_note, "holds_for_this_tag": bool(ga_ok and na_ok),
            "ga_stages": [{k: st.get(k) for k in ("stage", "n_acc", "n_err", "pooled_rate_le_criterion_exact",
                                                  "criterion_min_alpha_mean")} for st in ga.get("stages", [])],
            "na_B256_stages": [{k: st.get(k) for k in ("stage", "n_acc", "n_err", "pooled_rate_le_criterion_exact",
                                                       "criterion_min_alpha_mean")} for st in na256.get("stages", [])]}


def condition(outs: dict) -> dict:
    """Plan section 5 (S30): the fixed sentence is added only when the condition holds on both main tags."""
    missing = [t for t in MAIN_TAGS if t not in outs]
    if missing:
        raise ValueError(f"main tags missing: {missing}")
    per = {t: condition_component(outs[t]["summary"]["ga"], outs[t]["summary"]["na"][str(CONDITION_BUDGET)])
           for t in MAIN_TAGS}
    holds = bool(all(per[t]["holds_for_this_tag"] for t in MAIN_TAGS))
    return {"holds": holds, "per_tag": per, "sentence": SENTENCE if holds else None,
            "rule": "both main tags: table (ga) n_acc(s) > 0 at all five stages and pooled error rate <= min(abar, abar_w(s)); "
                    "table (na) at B = 256: every stage with accepted inputs at or below the same criterion of that table; "
                    "compared from integer counts with exact rational arithmetic"}


# ------------------------------------------------------------------------------------- per seed
def _close(a, b, path, bad, tol=TOL):
    if a is None or b is None:
        if not (a is None and b is None):
            bad.append(f"{path}: {a!r} vs stored {b!r}")
        return
    if abs(float(a) - float(b)) > tol:
        bad.append(f"{path}: {a!r} vs stored {b!r}")


def seed_task(t: dict) -> dict:
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    pd_, pc, pt = d["p_exact_dev"], d["p_exact_cal"], d["p_exact_test"]
    yd, yc, yt = d["y_dev"].astype(int), d["y_cal"].astype(int), d["y_test"].astype(int)
    alpha = S11.A2.ALPHA_SCALE * float((pd_.argmax(1) != yd).mean())
    st11, st6, st8 = t["stored_s11"], t["stored_s6"], t["stored_s8"]
    bad = []
    if alpha != A1.alpha_from_dev(d):
        bad.append("alpha differs between S11 and A1 conventions")
    for name, ref in (("S11", st11["alpha"]), ("S6", st6["alpha"]), ("S8", st8["alpha"])):
        _close(alpha, ref, f"alpha vs stored {name}", bad)
    n_test = int(len(yt))
    # ---- (ga): comparison-grid ladder
    lad, _c_s = S11.ladder_record(pc, pt, yc, yt, seed, alpha)
    bad += S11.compare_record(lad, st11["ladder"], S11.LADDER_KEYS, TOL, "ladder vs stored S11")
    stE = st6["policies"]["E"]
    if bool(stE["certified"]) != bool(lad["certified"]):
        bad.append(f"certified {lad['certified']} vs stored S6 E {stE['certified']}")
    ga = {"certified": bool(lad["certified"])}
    if lad["certified"] and not bad:
        ac, pr, sh = E2.ladder_decide(E2.ladder_sim(pt, np.random.default_rng(2000 + seed)), lad["lambda"], lad["dshot"])
        cnt = stage_counts(ac, pr, sh, yt)
        sa, se = sum(cnt["n_acc"]), sum(cnt["n_err"])
        _close(sa / n_test, st11["ladder"]["test_cov"], "sum n_acc / n_test vs S11 test_cov", bad)
        _close((se / sa) if sa else 0.0, st11["ladder"]["test_risk"], "sum n_err / sum n_acc vs S11 test_risk", bad)
        _close(float(sh.mean()), st11["ladder"]["test_shots"], "test mean shots vs S11 test_shots", bad)
        if (float(stE["lambda"]), float(stE["dshot"])) != (lad["lambda"], lad["dshot"]):
            bad.append("S6 E configuration differs from the S11 ladder configuration")
        for s, M in enumerate(STAGES):
            if cnt["n_acc"][s] != stE["stop_stage_accepted"][str(M)]:
                bad.append(f"stage {M}: n_acc {cnt['n_acc'][s]} vs stored S6 {stE['stop_stage_accepted'][str(M)]}")
            if cnt["n_def"][s] != stE["stop_stage_not_accepted"][str(M)]:
                bad.append(f"stage {M}: n_def {cnt['n_def'][s]} vs stored S6 {stE['stop_stage_not_accepted'][str(M)]}")
        if sa + sum(cnt["n_def"]) != n_test:
            bad.append(f"stage sums {sa + sum(cnt['n_def'])} differ from the test size {n_test}")
        ga.update({"lambda": lad["lambda"], "dshot": lad["dshot"], "cal_accepted": lad["cal_accepted"],
                   "test_cov": lad["test_cov"], "test_risk": lad["test_risk"], "test_shots": lad["test_shots"],
                   "counts": cnt})
    # ---- (na): joint-grid ladder deployments
    na = {}
    p_test = np.asarray(d["p_exact_test"])
    for B in JOINT_BUDGETS:
        dep = st8["procedures"]["fs_d54"]["by_budget"].get(str(B))
        if dep is None or dep["policy"] != "ladder":
            na[str(B)] = None
            continue
        acc, pred, sh = A1.ladder_decide(A1.ladder_sim(p_test, np.random.default_rng(A1.SEED_TEST + seed)),
                                         dep["lambda"], dep["dshot"])
        tcov = float(acc.mean())
        trisk = float((pred[acc] != yt[acc]).mean()) if acc.any() else None
        tcost = float(sh.mean())
        if (tcov, trisk, tcost) != (dep["test_cov"], dep["test_risk"], dep["test_cost"]):
            bad.append(f"(na) B={B}: redrawn (cov, risk, shots) {(tcov, trisk, tcost)} vs stored fs_d54 "
                       f"{(dep['test_cov'], dep['test_risk'], dep['test_cost'])}")
            continue
        cnt = stage_counts(acc, pred, sh, yt)
        if sum(cnt["n_acc"]) + sum(cnt["n_def"]) != n_test:
            bad.append(f"(na) B={B}: stage sums differ from the test size")
        na[str(B)] = {"lambda": dep["lambda"], "dshot": dep["dshot"], "test_cov": tcov, "test_risk": trisk,
                      "test_shots": tcost, "counts": cnt}
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad[:6])
                         + (f" | ... {len(bad)} in all" if len(bad) > 6 else ""))
    return {"seed": seed, "alpha": alpha, "n_test": n_test, "ga": ga, "na": na}


# ------------------------------------------------------------------------------------- summary
def summarise(rows: list) -> dict:
    ga_entries = [{"seed": r["seed"], "alpha": r["alpha"], "counts": r["ga"]["counts"], "test_risk": r["ga"]["test_risk"]}
                  for r in rows if r["ga"]["certified"]]
    ga = pooled_block(ga_entries, seed_means=True)
    ga["n_seeds_uncertified_left_out"] = int(sum(not r["ga"]["certified"] for r in rows))
    ga["seeds_uncertified_left_out"] = [r["seed"] for r in rows if not r["ga"]["certified"]]
    na = {}
    for B in JOINT_BUDGETS:
        ent = [{"seed": r["seed"], "alpha": r["alpha"], "counts": r["na"][str(B)]["counts"],
                "test_risk": r["na"][str(B)]["test_risk"]} for r in rows if r["na"][str(B)] is not None]
        na[str(B)] = pooled_block(ent, seed_means=False)
    return {"n_seeds": len(rows), "ga": ga, "na": na,
            "condition_component": condition_component(ga, na[str(CONDITION_BUDGET)])}


# ------------------------------------------------------------------------------------- driver
def free_memory_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().available / 2 ** 30, 2)
    except Exception:
        return None


def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def _stored_rows(path: Path, seeds: list):
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != list(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {list(seeds)}")
    return blob, rows


def stored_paths(rd: Path, tag: str) -> dict:
    return {"s11": rd / f"cc_s11_fine_fixed_{tag}.json", "s6": rd / f"cc_s6_early_deferral_{tag}.json",
            "s8": rd / f"cc_s8_fs_levels_{tag}.json"}


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def build_parser():
    ap = argparse.ArgumentParser(description="S30: selective risk of the ladder by stopping stage")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S6, S8, S11 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the output is written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="writes cc_s30_stage_risk_<tag>_<label>.json (a repeated run)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression checks only; nothing new is printed and nothing is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    out_path = od / (f"cc_s30_stage_risk_{tag}" + (f"_{a.label}" if a.label else "") + ".json")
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
    paths = stored_paths(rd, tag)
    stored = {k: _stored_rows(p, seeds) for k, p in paths.items()}
    mem0 = free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")

    def log(msg):
        print(msg, flush=True)

    t0 = time.time()
    t_start = _dt.datetime.now().isoformat(timespec="seconds")
    log(f"S30 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={thread_env()} | free memory "
        f"{mem0} GB | plan SHA-256 matches | {'CHECKS ONLY' if a.checks_only else 'full run'} | start {t_start}")
    tasks = [{"h": KEY, "seed": s, "dump": str(dumps[s]),
              "stored_s11": {k: stored["s11"][1][s][k] for k in ("alpha", "ladder")},
              "stored_s6": {"alpha": stored["s6"][1][s]["alpha"], "policies": {"E": stored["s6"][1][s]["policies"]["E"]}},
              "stored_s8": {"alpha": stored["s8"][1][s]["alpha"],
                            "procedures": {"fs_d54": stored["s8"][1][s]["procedures"]["fs_d54"]}}} for s in seeds]
    res = S17.run_tasks(seed_task, tasks, a.workers, "seeds", log)
    rows = [res[(KEY, s)] for s in seeds]
    # ---- every regression check has passed (a failed check raised before this line)
    n_ga = int(sum(r["ga"]["certified"] for r in rows))
    n_na = {str(B): int(sum(r["na"][str(B)] is not None for r in rows)) for B in JOINT_BUDGETS}
    regression = {
        "ga_ladder_record_equals_stored_S11": {"compared": "S11.ladder_record (LADDER_KEYS) vs per_seed[].ladder; sum n_acc / "
                                                           "n_test, sum n_err / sum n_acc, test mean shots vs test_cov, "
                                                           "test_risk, test_shots", "n_seeds": len(rows),
                                               "n_certified": n_ga, "tolerance": TOL, "pass": True},
        "ga_stage_counts_equal_stored_S6_E": {"compared": "n_acc(s), n_def(s) vs per_seed[].policies.E.stop_stage_accepted / "
                                                          "stop_stage_not_accepted (integers); stage sums = test size",
                                              "n_seeds": n_ga, "exact": True, "pass": True},
        "na_redraw_equals_stored_S8_fs_d54": {"compared": "test_cov, test_risk, test_cost of every ladder deployment at "
                                                          "B in {256, 512, 1024} (exact)", "n_deployments": n_na,
                                              "exact": True, "pass": True},
        "alpha_equals_stored_S8_S11_S6": {"n_seeds": len(rows), "tolerance": TOL, "pass": True}}
    log(f"  PASS (ga): S11 ladder records, coverage, risk, shots and S6 stage counts equal the stored values ({n_ga} certified "
        f"seeds); (na): redrawn ladder deployments equal the stored fs_d54 ({n_na})")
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
    config = {
        "tag": tag, "dataset": DATASET.get(tag), "plan": PLAN, "audit": AUDIT_REL, "seeds": seeds,
        "role": ("confirmation seeds: descriptive values (already opened test split; no verdict is re-judged)"
                 if tag.endswith("_cf") else ("main tag" if tag in MAIN_TAGS else
                                              "third dataset: descriptive values, not a judged item (D44 verdict unchanged)")),
        "targets": {"ga": "ladder certified on the comparison grid alone (E2.LAMBDA_GRID 28 x delta_shot 3, Bonferroni delta/84, "
                          "largest calibration acceptance; S11.ladder_record); test E2.ladder_decide(E2.ladder_sim(p_test, "
                          "default_rng(2000 + seed)))",
                    "na": "joint-grid deployments (stored S8 fs_d54, delta/54) whose policy is the ladder, B in {256, 512, "
                          "1024} separately; test A1.ladder_decide(A1.ladder_sim(p_test, default_rng(2000 + seed)))"},
        "stage": "from the shots returned by the ladder: 64 -> 1, 128 -> 2, 256 -> 3, 512 -> 4, 1024 -> 5",
        "n_def_5": "deferred at the last stage by the rule plus unresolved after the last stage (not separable by shots)",
        "pooled": "counts summed over the seeds of the table; Clopper-Pearson 95% intervals are descriptive (classifiers and "
                  "thresholds differ between seeds and the test splits overlap)",
        "seed_mean": f"(ga) only: per-seed stage error rates averaged over seeds with at least {MIN_ACCEPTED_FOR_SEED_MEAN} "
                     "inputs accepted at that stage, with the mean alpha of the same seeds; table (na) reports pooled counts only",
        "reference_targets": "abar = simple mean of alpha over the seeds of the table; abar_w(s) = alpha weighted by the seed's "
                             "n_acc(s); a stage with n_acc(s) = 0 has no pooled error rate",
        "alpha_scale": A1.ALPHA_SCALE, "delta": A1.DELTA_FWER, "joint_budgets": list(JOINT_BUDGETS)}
    out = {"config": config,
           "provenance": {"script": f"scripts/20_analysis/{Path(__file__).name}", "script_sha256": script_sha,
                          "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
                          "command_line": [Path(sys.executable).name] + (list(argv) if argv is not None else sys.argv[1:]),
                          "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform(), "thread_env": thread_env(), "workers": a.workers,
                          "free_memory_gb_at_start": mem0,
                          "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256,
                          "audit_sha256": S17.sha256_file(ROOT / AUDIT_REL) if (ROOT / AUDIT_REL).exists() else None,
                          "audit_sha256_embedded": AUDIT_SHA256, "modules": mh,
                          "stored_file_sha256": {p.name: S17.sha256_file(p) for p in paths.values()},
                          "dumps_sha256": {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds},
                          "elapsed_sec": round(time.time() - t0, 1)},
           "regression": regression, "summary": summary, "per_seed": rows}
    S21.write_exclusive(out_path, out)
    ga = summary["ga"]
    log(f"  (ga) seeds {ga['n_seeds']}, overall pooled risk {ga['overall_pooled_selective_risk']:.4f}, alpha mean "
        f"{ga['alpha_mean']:.4f}")
    for st in ga["stages"]:
        r = "-" if st["pooled_error_rate"] is None else f"{st['pooled_error_rate']:.4f}"
        log(f"    stage {st['stage']}: share {st['share_of_accepted'] or 0:.4f} n_acc {st['n_acc']} n_err {st['n_err']} rate {r}")
    log(f"  condition component for this tag: {summary['condition_component']['holds_for_this_tag']}")
    log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
    return out


if __name__ == "__main__":
    main()
