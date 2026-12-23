# -*- coding: utf-8 -*-
"""S36 family-wise error checks of the weighted fallback allocation (plan v18 section 2.5): synthetic data and the S35b unit
population.

Plan:  docs/03_protocols/06_audit_response_plan_v18.md section 2.5 (final; SHA-256 checked at the start and the end)
Audit: docs/05_review/40_fable_audit_plan_v18.md (required changes R7, R8; recommendation 2; traps 6 and 14)

--mode synthetic (output cc_s36_fwer_synthetic.json, log log_s36_fwer_synthetic.txt)
  18 chains x 20 nodes, R = 20,000 (A1.V2A_R), family-wise level delta/3 (L = delta/54, e = delta/1080), the five weights.
  Generator default_rng([36000, scenario, w index]) (both counted from 1, trap 6). Scenarios:
    1  every null true, independent uniform p:            exact 1 - prod(1 - a(c, t))
    2  order positions 0..4 false (p = 0), rest uniform:   exact 1 - prod_c[(1 - A_c) prod_{t>5}(1 - a(c, t))], A_c = a(c,0..5)
    3  even order positions false (p = 0), odd uniform:    exact 1 - prod_c prod_{odd t}(1 - a(c, t-1) - a(c, t))
    4  every null true, one uniform U per replication, p(c, t) = (U - sum of the initial levels of the nodes before (c, t)) mod 1
       (nodes ordered chain by chain, order position within a chain): exact delta/3.
  Draws: scenarios 1 to 3 take rng.random((R, 18, 20)) in fixed chunks (the same stream as one call), scenario 4 rng.random(R).
  Judgement per cell (4 x 5): |frequency - exact| <= 4 SE (SE = sqrt(exact (1 - exact) / R)) and the one-sided Clopper-Pearson
  lower bound at confidence 1 - 0.001/20 is <= delta/3. A failing cell is recomputed once with default_rng([36001, scenario,
  w index]) and R = 200,000 under the same criteria; a second failure stops the run without output. Both values are recorded.

--mode population --tag <q12_ts | sb_ts | mg_ts> (output cc_s36_fwer_population_<tag>.json, log log_s36_fwer_population_<tag>.txt)
  The S35b unit population of seeds 0..19 (S35b.unit_arrays, S35b.make_population(..., su_u=None), J = 8, shot key 35100), the
  iid design only, generator S35b.design_rng(g, "iid", s) with one S35b.draw_units per replication (sorted), sums S35b.colsum,
  K = 10,000. Per replication: p = A1.binom_pvalues at the main alpha; the five fallback weights at delta/3, bonf_d1080, and
  S35b.certify_batch (fs_d18, fs_d54, bonf_d360, positive control at delta per configuration). A family-wise error is any
  rejected configuration with population risk R(c) > alpha.
  Regression (any failure stops without output): (a) N_u, alpha, m2_null_configurations equal the stored
  cc_s35_design_validity_<tag>.json; (b) fb_w1_d3's fwer_reps, n_certified_sum, n_reps_with_certified equal the stored
  designs.iid.M2.fs_d54 (so does fs_d54 from S35b.certify_batch); (c) bonf_d360 and the positive control fwer_reps equal the
  stored values; (d) every replication: fb_w1_d3 equals A1.fixed_sequence_reject at delta/54 and fb_w0_d3 contains bonf_d1080.
  (b) and (c) apply at K = 10,000 (the stored K); a partial run with another K records them as not applicable.

Usage:  python scripts/20_analysis/cc_s36_fwer_check.py --mode synthetic [--checks-only]
        python scripts/20_analysis/cc_s36_fwer_check.py --mode population --tag sb_ts [--workers 2] [--checks-only]
                                                        [--seeds 0 --label X] [--reps 200 --label X]
Outputs are created exclusively and never overwritten; --checks-only writes nothing and prints no new value.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(HERE))
import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s21_fixed_only_grid as S21  # noqa: E402
import cc_s35_design_validity as S35b  # noqa: E402
import cc_s36_fallback as S36  # noqa: E402

PLAN = "docs/03_protocols/06_audit_response_plan_v18.md section 2.5 (S36 family-wise error checks)"
NC, NL, L_JOINT = S36.NC, S36.NL, S36.L_JOINT
DELTA = A1.DELTA_FWER
FAMILY = DELTA / 3
L3, E3 = S36.LEVELS["d3"]["L"], S36.LEVELS["d3"]["e"]
WEIGHTS = S36.WEIGHTS
O_PRI = S36.O_PRI

# ---- synthetic (plan 2.5, audit R8) -----------------------------------------------------------------------------------
R_SYN = A1.V2A_R                                       # 20,000
R_RETRY = 200_000
KEY_SYN, KEY_RETRY = 36000, 36001
SE_MULT = 4.0
SYN_CONF_ALPHA = 0.001 / 20
N_FALSE_HEAD = 5                                       # scenario 2: order positions 0..4 false
SCENARIOS = {1: "every null true, independent uniform p",
             2: "order positions 0..4 false (p = 0), the rest true and independent uniform",
             3: "even order positions false (p = 0), odd positions true and independent uniform",
             4: "every null true; one uniform U, p(c, t) = (U - initial levels of the earlier nodes) mod 1 (disjoint "
                "rejection regions)"}
SYN_CHUNK = 2000

# ---- population (plan 2.5, audit R7) ----------------------------------------------------------------------------------
POP_TAGS = ("q12_ts", "sb_ts", "mg_ts")
K_POP = 10_000
DESIGN = "iid"
PC = S35b.PC
JUDGED = [S36.proc_name(w, "d3") for w in WEIGHTS] + ["bonf_d1080"]
REG_STORED = ("fs_d54", "bonf_d360", PC)
COUNTERS = ("fwer_reps", "n_certified_sum", "n_reps_with_certified")
N_CELLS_R36_5 = 3 * 20 * 6                             # tags x seeds x procedures
R36_5_ALPHA = 0.05 / N_CELLS_R36_5
assert N_CELLS_R36_5 == 360 and len(JUDGED) == 6 and S35b.J == 8 and S35b.SEED_UNITS == 35100
assert all(S36.TAG_INDEX[t] == S35b.TAG_INDEX[t] for t in POP_TAGS)
assert S35b.PC_LEVEL == DELTA and S35b.PC_BOUND == A1.V2B_FWER_BOUND and S35b.PC_ALPHA == A1.V2B_POWER_ALPHA


# ------------------------------------------------------------------------------------- synthetic: definitions
def false_positions(scenario: int) -> np.ndarray:
    """False nulls by ORDER position [C, H] (p = 0 there)."""
    f = np.zeros((NC, NL), dtype=bool)
    if scenario == 2:
        f[:, :N_FALSE_HEAD] = True
    elif scenario == 3:
        f[:, 0::2] = True
    return f


def to_nodes(x_ord, order=O_PRI) -> np.ndarray:
    """An array by order position [C, H] placed at the original node positions."""
    out = np.empty(np.asarray(x_ord).shape, dtype=np.asarray(x_ord).dtype)
    np.put_along_axis(out, np.asarray(order), np.asarray(x_ord), axis=-1)
    return out


def offsets(init) -> np.ndarray:
    """Scenario 4: sum of the initial levels of the nodes before (c, t), nodes chain by chain and by order position [C, H]."""
    flat = np.asarray(init, dtype=float).reshape(-1)
    return np.concatenate([[0.0], np.cumsum(flat)[:-1]]).reshape(np.asarray(init).shape)


def exact_recursive(init, false_ord) -> float:
    """FWER of one pass per chain with independent uniform true nulls and p = 0 at false nulls: given no error so far the passed
    level is deterministic (a false node passes its level when it is positive, a true node that is not rejected passes 0)."""
    a = np.asarray(init, dtype=float)
    f = np.asarray(false_ord, dtype=bool)
    q = 1.0
    for c in range(a.shape[0]):
        r = 0.0
        for t in range(a.shape[1]):
            ell = a[c, t] + r
            if f[c, t]:
                r = ell if ell > 0 else 0.0
            else:
                q *= 1.0 - min(ell, 1.0)
                r = 0.0
    return 1.0 - q


def exact_closed(scenario: int, init) -> float:
    """The closed forms of plan 2.5 (scenario 3 from the same reasoning: a false even node passes a(c, t-1) to the odd node)."""
    a = np.asarray(init, dtype=float)
    if scenario == 1:
        return float(1.0 - np.prod(1.0 - a))
    if scenario == 2:
        A = a[:, :N_FALSE_HEAD + 1].sum(1)
        return float(1.0 - np.prod((1.0 - A) * np.prod(1.0 - a[:, N_FALSE_HEAD + 1:], axis=1)))
    if scenario == 3:
        H = a.shape[1]
        return float(1.0 - np.prod([1.0 - a[:, t - 1] - a[:, t] for t in range(1, H, 2)]))
    if scenario == 4:
        return float(a.sum())
    raise ValueError(scenario)


def synthetic_errors(scenario: int, w_index: int, w: float, R: int, key: int, chunk: int = SYN_CHUNK) -> int:
    """Number of replications with a rejected true null; default_rng([key, scenario, w_index])."""
    rng = np.random.default_rng([key, scenario, w_index])
    init = S36.init_levels(w, L3, E3)
    false_nodes = to_nodes(false_positions(scenario))
    off_nodes = to_nodes(offsets(init)) if scenario == 4 else None
    n_err = 0
    for start in range(0, R, chunk):
        nb = min(chunk, R - start)
        if scenario == 4:
            U = rng.random(nb)
            p = np.mod(U[:, None, None] - off_nodes[None, :, :], 1.0)
        else:
            p = rng.random((nb, NC, NL))
            p[:, false_nodes] = 0.0
        rej, _lev = S36.fallback_reject(p, O_PRI, init)
        n_err += int((rej & ~false_nodes[None]).any(axis=(1, 2)).sum())
    return n_err


def judge_cell(x: int, R: int, exact: float) -> dict:
    freq = x / R
    se = math.sqrt(exact * (1.0 - exact) / R)
    se_emp = math.sqrt(max(freq * (1.0 - freq), 0.0) / R)
    cp = A1._cp_lower(x, R, SYN_CONF_ALPHA)
    within = bool(abs(freq - exact) <= SE_MULT * se)
    cp_ok = bool(cp <= FAMILY)
    return {"R": R, "n_errors": int(x), "frequency": freq, "exact": exact, "se_exact": se, "se_empirical": se_emp,
            "z": (freq - exact) / se if se > 0 else None, "within_4se": within, "cp_lower": cp,
            "cp_lower_confidence": 1.0 - SYN_CONF_ALPHA, "cp_lower_at_most_family": cp_ok, "pass": bool(within and cp_ok)}


def run_synthetic(log) -> dict:
    cells, failed_first = {}, []
    for sc in SCENARIOS:
        for wi, w in enumerate(WEIGHTS, start=1):
            init = S36.init_levels(w, L3, E3)
            ex = exact_closed(sc, init)
            if sc != 4:
                exr = exact_recursive(init, false_positions(sc))
                if not abs(exr - ex) <= 1e-12:
                    raise SystemExit(f"INTERNAL CHECK FAILED: closed form {ex!r} and recursion {exr!r} differ (scenario {sc}, "
                                     f"w {w:g})")
            else:
                exr = None
                if not abs(ex - FAMILY) <= 1e-15:
                    raise SystemExit(f"INTERNAL CHECK FAILED: scenario 4 level sum {ex!r} differs from delta/3")
            t0 = time.time()
            x = synthetic_errors(sc, wi, w, R_SYN, KEY_SYN)
            rec = {"scenario": sc, "w_index": wi, "w": w, "key": [KEY_SYN, sc, wi], "exact_recursive": exr,
                   "first": judge_cell(x, R_SYN, ex), "retry": None, "elapsed_sec": round(time.time() - t0, 2)}
            if not rec["first"]["pass"]:
                failed_first.append(f"s{sc}_w{wi}")
                x2 = synthetic_errors(sc, wi, w, R_RETRY, KEY_RETRY)
                rec["retry"] = {"key": [KEY_RETRY, sc, wi], **judge_cell(x2, R_RETRY, ex)}
            rec["pass"] = bool(rec["first"]["pass"] or (rec["retry"] is not None and rec["retry"]["pass"]))
            cells[f"s{sc}_w{wi}"] = rec
            log(f"  scenario {sc} w {w:g}: {'PASS' if rec['pass'] else 'FAIL'}"
                + (" (after the second key)" if rec["retry"] is not None else ""))
    bad = [k for k, v in cells.items() if not v["pass"]]
    if bad:
        raise SystemExit(f"SYNTHETIC CHECK FAILED after the second key (implementation error; no output written): {bad}")
    return {"cells": cells, "n_cells": len(cells), "cells_failed_first_key": failed_first,
            "n_cells_recomputed": len(failed_first), "pass": True}


# ------------------------------------------------------------------------------------- population
def pop_counters() -> dict:
    return {"fwer_reps": 0, "n_certified_sum": 0, "n_reps_with_certified": 0, "max_acceptance_sum": 0.0}


def simulate_population(pop: dict, g: int, seed: int, K: int, chunk: int = S35b.CHUNK) -> dict:
    """K iid replications in S35b's draw order; counters per procedure and the per-replication check (d)."""
    G = S35b.design_rng(g, DESIGN, seed)
    acc8, err8, null, alpha = pop["acc8"], pop["err8"], pop["null"], pop["alpha"]
    a_row = pop["a"][None, :]
    inits = {S36.proc_name(w, "d3"): S36.init_levels(w, L3, E3) for w in WEIGHTS}
    names = JUDGED + ["fs_d18", "fs_d54", "bonf_d360", PC]
    cnt = {n: pop_counters() for n in names}
    n_d = 0
    for start in range(0, K, chunk):
        nb = min(chunk, K - start)
        Mb = np.empty((nb, L_JOINT), dtype=np.int64)
        Kb = np.empty((nb, L_JOINT), dtype=np.int64)
        for r in range(nb):
            idx = np.sort(S35b.draw_units(G, DESIGN, pop["N_p"], pop["J"], pop["n_cal"], pop["class_rows"], pop["n_class"]))
            Mb[r] = S35b.colsum(acc8, idx)
            Kb[r] = S35b.colsum(err8, idx)
        p = A1.binom_pvalues(Kb, Mb, alpha).reshape(nb, NC, NL)
        masks = dict(S35b.certify_batch(p))
        masks["bonf_d1080"] = A1.single_config_reject(p, E3)
        for name, init in inits.items():
            masks[name], _lev = S36.fallback_reject(p, O_PRI, init)
        if not np.array_equal(masks[S36.proc_name(1.0, "d3")], A1.fixed_sequence_reject(p, O_PRI, L3)):
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): (d) fb_w1_d3 differs from "
                             f"A1.fixed_sequence_reject in replications {start}..{start + nb - 1}")
        if (masks["bonf_d1080"] & ~masks[S36.proc_name(0.0, "d3")]).any():
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): (d) fb_w0_d3 does not contain bonf_d1080 "
                             f"in replications {start}..{start + nb - 1}")
        n_d += nb
        for name in names:
            cf = masks[name].reshape(nb, L_JOINT)
            anyc = cf.any(1)
            rec = cnt[name]
            rec["fwer_reps"] += int((cf & null[None, :]).any(1).sum())
            rec["n_certified_sum"] += int(cf.sum())
            rec["n_reps_with_certified"] += int(anyc.sum())
            if anyc.any():
                rec["max_acceptance_sum"] += float(np.where(cf, a_row, -1.0).max(1)[anyc].sum())
    return {"counters": cnt, "n_replications_checked_d": n_d}


def pop_seed_task(t: dict) -> dict:
    t0 = time.time()
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    pc, pt = np.asarray(d["p_exact_cal"], float), np.asarray(d["p_exact_test"], float)
    yc, yt = np.asarray(d["y_cal"]).astype(int), np.asarray(d["y_test"]).astype(int)
    p_pool, y_pool = np.concatenate([pc, pt]), np.concatenate([yc, yt])
    n_class = tuple(int((yc == y).sum()) for y in S35b.CLASSES)
    alpha = A1.alpha_from_dev(d)
    p_units, _y_units, acc, err, _cost = S35b.unit_arrays(p_pool, y_pool, seed)
    N_u = p_units.shape[0]
    del p_units, _y_units
    acc_u = np.ascontiguousarray(acc.reshape(L_JOINT, N_u).T)
    del acc
    err_u = np.ascontiguousarray(err.reshape(L_JOINT, N_u).T)
    del err
    pop = S35b.make_population(acc_u, err_u, y_pool, S35b.J, n_class, alpha, ladder_cost=None, su_u=None)
    del acc_u, err_u
    st = t["stored"]
    bad = []
    if pop["N_u"] != st["N_u"]:
        bad.append(f"(a) N_u {pop['N_u']} vs stored {st['N_u']}")
    if pop["alpha"] != st["alpha"]:
        bad.append(f"(a) alpha {pop['alpha']!r} vs stored {st['alpha']!r}")
    if np.flatnonzero(pop["null"]).tolist() != list(st["m2_null_configurations"]):
        bad.append("(a) m2_null_configurations differ from the stored list")
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad))
    t_setup = time.time() - t0
    sim = simulate_population(pop, t["g"], seed, t["K"])
    cnt = sim["counters"]
    reg_bc = None
    if t["K"] == st["K"]:
        bad = []
        sm = st["M2"]
        for name, ours in ((S36.proc_name(1.0, "d3"), "fs_d54"), ("fs_d54", "fs_d54")):
            for key in COUNTERS:
                if cnt[name][key] != sm[ours][key]:
                    bad.append(f"(b) {name}.{key} {cnt[name][key]} vs stored {ours}.{key} {sm[ours][key]}")
        for name in ("bonf_d360", PC):
            if cnt[name]["fwer_reps"] != sm[name]["fwer_reps"]:
                bad.append(f"(c) {name}.fwer_reps {cnt[name]['fwer_reps']} vs stored {sm[name]['fwer_reps']}")
        if bad:
            raise SystemExit(f"REGRESSION FAILED seed {seed} (no output written): " + " | ".join(bad))
        reg_bc = {"applies": True, "pass": True}
    else:
        reg_bc = {"applies": False, "reason": f"K = {t['K']} differs from the stored K = {st['K']} (partial run)"}
    out = {"seed": seed, "g": int(t["g"]), "K": int(t["K"]), "n_cal": int(len(yc)), "N_p": pop["N_p"], "J": pop["J"],
           "N_u": pop["N_u"], "alpha": alpha, "n_null_configurations": int(pop["null"].sum()),
           "regression": {"a": True, "b_c": reg_bc, "d_replications": sim["n_replications_checked_d"]},
           "timing": {"setup_sec": round(t_setup, 1), "total_sec": round(time.time() - t0, 1)},
           "peak_rss_mb": S36.peak_rss_mb()}
    if not t["checks_only"]:
        out["counters"] = cnt
    return out


def pop_summary(rows: list, K: int) -> dict:
    procs = {}
    for name in JUDGED + ["fs_d54", "bonf_d360", PC]:
        per = []
        for r in rows:
            x = r["counters"][name]
            nw = x["n_reps_with_certified"]
            per.append({"seed": r["seed"], "fwer_reps": x["fwer_reps"], "fwer_frequency": x["fwer_reps"] / K,
                        "cp_lower_r36_5": A1._cp_lower(x["fwer_reps"], K, R36_5_ALPHA),
                        "cp_lower_95": A1._cp_lower(x["fwer_reps"], K, S35b.PC_ALPHA),
                        "mean_n_certified": x["n_certified_sum"] / K, "share_reps_with_certified": nw / K,
                        "mean_max_acceptance_certified": (x["max_acceptance_sum"] / nw) if nw else None})
        fw = [p["fwer_frequency"] for p in per]
        blk = {"per_seed": per, "mean_fwer_frequency": float(np.mean(fw)), "max_fwer_frequency": float(np.max(fw)),
               "max_cp_lower_r36_5": float(max(p["cp_lower_r36_5"] for p in per)),
               "mean_n_certified": float(np.mean([p["mean_n_certified"] for p in per]))}
        if name in JUDGED:
            blk["judged_in_R36_5"] = True
            blk["all_cp_lower_at_most_delta_over_3"] = bool(all(p["cp_lower_r36_5"] <= FAMILY for p in per))
            blk["seeds_cp_lower_above_delta_over_3"] = [p["seed"] for p in per if p["cp_lower_r36_5"] > FAMILY]
        elif name == PC:
            flagged = [p["seed"] for p in per if p["cp_lower_95"] > S35b.PC_BOUND]
            blk.update({"level": S35b.PC_LEVEL, "flag_rule": "one-sided 95% CP lower bound of the error frequency > delta",
                        "n_seeds_flagged": len(flagged), "flagged_seeds": flagged})
        procs[name] = blk
    judged_ok = all(procs[n]["all_cp_lower_at_most_delta_over_3"] for n in JUDGED)
    return {"n_seeds": len(rows), "K": K, "procedures": procs,
            "R36_5_inputs": {"cells_this_tag": len(rows) * len(JUDGED), "confidence": 1.0 - R36_5_ALPHA,
                             "n_cells_total_plan": N_CELLS_R36_5, "all_cells_at_most_delta_over_3": bool(judged_ok),
                             "positive_control_flagged_seeds": procs[PC]["n_seeds_flagged"],
                             "power_confirmed": bool(procs[PC]["n_seeds_flagged"] > 0)}}


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S36 family-wise error checks: synthetic data and the S35b unit population")
    ap.add_argument("--mode", required=True, choices=("synthetic", "population"))
    ap.add_argument("--tag", default=None, choices=POP_TAGS, help="population mode: the tag")
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S35b results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the JSON and the log are written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="population mode: processes over the seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="letters and digits appended to the output names (repeated or partial run)")
    ap.add_argument("--seeds", default=None, help="population mode: subset of the seeds (needs --label or --checks-only)")
    ap.add_argument("--reps", type=int, default=K_POP, help="population mode: replications K (other than 10000 needs --label)")
    ap.add_argument("--checks-only", action="store_true",
                    help="checks only (synthetic judgement or population regression); nothing new is printed or written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    rd, od = Path(a.results_dir), Path(a.out_dir)
    if a.mode == "synthetic":
        if a.tag is not None or a.seeds is not None or a.reps != K_POP:
            raise SystemExit("REFUSED: --tag, --seeds and --reps belong to the population mode")
        stem = "synthetic" + (f"_{a.label}" if a.label else "")
    else:
        if a.tag is None:
            raise SystemExit("REFUSED: --mode population needs --tag")
        if a.reps < 2:
            raise SystemExit("REFUSED: --reps must be at least 2")
        if a.reps != K_POP and a.label is None:
            raise SystemExit(f"REFUSED: --reps other than {K_POP} is a partial run and needs --label")
        if a.checks_only and a.reps != K_POP:
            raise SystemExit(f"REFUSED: --checks-only compares with the stored counters and needs --reps {K_POP}")
        stem = f"population_{a.tag}" + (f"_{a.label}" if a.label else "")
    out_path = od / f"cc_s36_fwer_{stem}.json"
    log_path = od / f"log_s36_fwer_{stem}.txt"
    if not a.checks_only:
        for pth in (out_path, log_path):
            if pth.exists():
                raise SystemExit(f"REFUSED: output {pth} already exists")
    plan_sha = S36.check_plan()
    fz0 = S36.check_frozen("REFUSED")
    script_sha = S17.sha256_file(Path(__file__))
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")
    stored_path, dumps, seeds, plan_seeds, st_rows = None, None, None, None, None
    if a.mode == "population":
        plan_seeds = list(S36.TAG_SEEDS[a.tag])
        seeds = S36.parse_seeds(a.seeds, plan_seeds, a.label, a.checks_only)
        dumps = S17.seed_files(rd / "instances", a.tag)
        if sorted(dumps) != plan_seeds:
            raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {plan_seeds}")
        stored_path = rd / f"cc_s35_design_validity_{a.tag}.json"
        _blob, st_rows = S36.stored_rows(stored_path, plan_seeds)
        del _blob
        for s in seeds:
            if int(st_rows[s]["g"]) != S36.TAG_INDEX[a.tag] or int(st_rows[s]["K"]) != K_POP:
                raise SystemExit(f"REFUSED: stored S35b seed {s} has g={st_rows[s]['g']}, K={st_rows[s]['K']}")
    log = S36.open_log(None if a.checks_only else log_path)
    try:
        t0 = time.time()
        t_start = _dt.datetime.now().isoformat(timespec="seconds")
        head = (f"S36 FWER check [{a.mode}" + (f" {a.tag}" if a.tag else "") + f"] | plan SHA-256 matches | frozen files match | "
                f"free memory {mem0} GB | threads={S36.thread_env()} | "
                + ("CHECKS ONLY" if a.checks_only else "run") + f" | start {t_start}")
        log(head)
        if a.mode == "synthetic":
            res = run_synthetic(log)
            if a.checks_only:
                log(f"checks only: synthetic judgement passes in every cell ({time.time() - t0:.1f}s); nothing written")
                return {"regression": {"synthetic_judgement": {"n_cells": res["n_cells"], "pass": True,
                                                               "n_cells_recomputed": res["n_cells_recomputed"]}}}
            fz1 = S36.final_guard(__file__, script_sha)
            prov = S36.base_provenance(__file__, script_sha, plan_sha, t_start, t0, argv, 1, mem0, fz0, fz1)
            config = {"plan": PLAN, "audit": S36.AUDIT_REL, "n_chains": NC, "n_nodes": NL, "R": R_SYN, "R_retry": R_RETRY,
                      "keys": {"first": f"default_rng([{KEY_SYN}, scenario, w index])",
                               "retry": f"default_rng([{KEY_RETRY}, scenario, w index])", "numbering": "from 1"},
                      "family_level": FAMILY, "L": L3, "e": E3, "weights": list(WEIGHTS), "scenarios": SCENARIOS,
                      "draws": "scenarios 1-3: rng.random((R, 18, 20)) in chunks of 2000 (same stream as one call); "
                               "scenario 4: rng.random(R)",
                      "scenario4_offsets": "nodes chain by chain, order position within the chain",
                      "judgement": "|frequency - exact| <= 4 sqrt(exact (1 - exact) / R) and one-sided CP lower bound at "
                                   "1 - 0.001/20 <= delta/3; a failing cell is recomputed once with the second key and "
                                   "R = 200,000; a second failure stops the run"}
            cnt = [0]
            out = S36.clean({"config": config, "provenance": prov, "regression": {"exact_closed_equals_recursion": True},
                             "summary": {k: v for k, v in res.items() if k != "cells"}, "cells": res["cells"]}, cnt)
            out["provenance"]["non_finite_values_converted_to_null"] = cnt[0]
            S21.write_exclusive(out_path, out)
            log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
            return out
        # ---- population
        tasks = [{"seed": s, "dump": str(dumps[s]), "g": S36.TAG_INDEX[a.tag], "K": int(a.reps), "checks_only": a.checks_only,
                  "stored": {"N_u": st_rows[s]["N_u"], "alpha": st_rows[s]["alpha"], "K": int(st_rows[s]["K"]),
                             "m2_null_configurations": st_rows[s]["m2_null_configurations"],
                             "M2": {n: st_rows[s]["designs"][DESIGN]["M2"][n] for n in REG_STORED}}} for s in seeds]
        del st_rows
        log(f"  tag {a.tag} g={S36.TAG_INDEX[a.tag]} seeds {seeds} K={a.reps} workers={a.workers}")
        res = S36.run_seed_tasks(pop_seed_task, tasks, a.workers, log,
                                 lambda r, i, n, el: (f"  seed {r['seed']:2d} done ({i}/{n}, {el:.0f}s; setup "
                                                      f"{r['timing']['setup_sec']:.0f}s, total {r['timing']['total_sec']:.0f}s, "
                                                      f"peak working set {r['peak_rss_mb']} MB)"))
        rows = [res[s] for s in seeds]
        bc_applies = all(r["regression"]["b_c"]["applies"] for r in rows)
        regression = {
            "a_population_equals_stored_S35b": {"compared": "N_u, alpha, m2_null_configurations", "n_seeds": len(rows),
                                                "exact": True, "pass": True},
            "b_fb_w1_d3_equals_stored_fs_d54": ({"compared": "fwer_reps, n_certified_sum, n_reps_with_certified of fb_w1_d3 and "
                                                             "of S35b.certify_batch fs_d54 vs designs.iid.M2.fs_d54",
                                                 "n_seeds": len(rows), "exact": True, "pass": True} if bc_applies else
                                                {"applies": False, "reason": rows[0]["regression"]["b_c"].get("reason")}),
            "c_bonf_d360_and_positive_control_equal_stored": ({"compared": "fwer_reps", "n_seeds": len(rows), "exact": True,
                                                               "pass": True} if bc_applies else
                                                              {"applies": False,
                                                               "reason": rows[0]["regression"]["b_c"].get("reason")}),
            "d_every_replication": {"compared": "fb_w1_d3 == A1.fixed_sequence_reject(p, o, delta/54); fb_w0_d3 contains "
                                                "bonf_d1080", "n_replications": int(sum(r["regression"]["d_replications"]
                                                                                         for r in rows)), "pass": True},
            "stored_file": stored_path.name, "seeds": seeds}
        log(f"  PASS regression (a), " + ("(b), (c), " if bc_applies else "(b), (c) not applicable (partial K), ")
            + f"(d) for {len(rows)} seeds")
        if a.checks_only:
            log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
            return {"regression": regression,
                    "timing": {str(r["seed"]): {**r["timing"], "peak_rss_mb": r["peak_rss_mb"]} for r in rows}}
        summary = pop_summary(rows, int(a.reps))
        summary["partial"] = bool(seeds != plan_seeds or a.reps != K_POP)
        fz1 = S36.final_guard(__file__, script_sha)
        prov = S36.base_provenance(__file__, script_sha, plan_sha, t_start, t0, argv, a.workers, mem0, fz0, fz1)
        prov["stored_file_sha256"] = {stored_path.name: S17.sha256_file(stored_path)}
        prov["dumps_sha256"] = {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds}
        config = {"plan": PLAN, "audit": S36.AUDIT_REL, "tag": a.tag, "g": S36.TAG_INDEX[a.tag], "seeds": seeds,
                  "K": int(a.reps), "design": DESIGN, "J": S35b.J, "shot_key": S35b.SEED_UNITS,
                  "generator": "S35b.design_rng(g, 'iid', seed) = default_rng([35200, g, 0, seed]); one S35b.draw_units per "
                               "replication, sorted; S35b.colsum",
                  "population": "S35b.unit_arrays + S35b.make_population(..., ladder_cost=None, su_u=None)",
                  "family_level": FAMILY, "L": L3, "e": E3, "weights": list(WEIGHTS), "judged_procedures": JUDGED,
                  "also_counted": ["fs_d54 (S35b.certify_batch)", "bonf_d360", PC],
                  "error": "a rejected configuration with population risk R(c) > alpha (the main alpha)",
                  "R36_5": f"one-sided CP lower bound at 1 - 0.05/{N_CELLS_R36_5} <= delta/3 for every tag, seed and judged "
                           f"procedure; positive control flagged when its one-sided 95% CP lower bound > delta"}
        cnt = [0]
        out = S36.clean({"config": config, "provenance": prov, "regression": regression, "summary": summary, "per_seed": rows},
                        cnt)
        out["provenance"]["non_finite_values_converted_to_null"] = cnt[0]
        S21.write_exclusive(out_path, out)
        log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
        return out
    finally:
        log.close()


if __name__ == "__main__":
    main()
