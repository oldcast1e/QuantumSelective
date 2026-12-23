# -*- coding: utf-8 -*-
"""S36 - weighted fallback allocation of each chain's level, on the same 360 calibration p-values as the main procedure, in the
overall-target setting (S8) and the class-wise setting (S34), at the family-wise levels delta and delta/3 (descriptive).

Plan:  docs/03_protocols/06_audit_response_plan_v18.md section 2 (final; its SHA-256 is checked at the start and at the end of
       every run and the run is refused when it differs)
Audit: docs/05_review/40_fable_audit_plan_v18.md (required changes R6, R11; recommendation 2; implementer traps 1 to 5)

Definitions (plan 2.2). Chain c (0..17) is tested in the main order o_c = A1.primary_order(A1.LAMBDA_GRID)[c] (lambda
descending); position t (from 0) of that order is node (c, t). At delta/3: L = DELTA_FWER / 54, e = DELTA_FWER / 1080; at the
nominal level delta: L = DELTA_FWER / 18, e = DELTA_FWER / 360. Initial levels a(c, 0) = w L + (1 - w) e, a(c, t) = (1 - w) e
(t >= 1), w in {0, 0.25, 0.5, 0.75, 1}; names fb_w<w>_d3 and fb_w<w>_d. One pass per chain: r = 0; at position t the level is
l = a(c, t) + r; reject when l > 0 and p <= l (NaN never rejects) and set r = l, otherwise set r = 0 and go on.

Settings (plan 2.3).
  overall:   A1.config_decisions(p_cal, y_cal, 1000, seed) -> A1.binom_pvalues at alpha = A1.alpha_from_dev(d) -> masks ->
             A1.select_and_deploy (unmodified).
  classwise: the call order of S34.seed_task: tau = S34.dev_prior(y_dev), S34.config_decisions_tau(p_cal, y_cal, 1000, seed,
             tau), S34.class_counts, targets S34.class_targets_tau(p_dev, y_dev, tau), S34.iu_pvalues (NaN where a class has no
             acceptance), masks, S34.deploy_tau(..., tau, alpha_class) with one test-draw cache per seed.
Blocking diagnostics per seed, setting and level (plan 2.3, audit R6): (i) chains whose head is not rejected at L (p <= L false,
NaN heads included; NaN heads counted apart), (ii) of those, chains with some node p <= e, (iii) nodes rejected by bonf and not
by fs, (iv) nodes rejected by fs and not by fb_w0, (v) per weight: rejections and rejections beyond fs and bonf (both readings:
count difference and set difference).

Regression and structural checks (plan 2.4; any failure stops the run without output):
  1. fs_d18, fs_d54 (n_certified, chain_prefix_len, by_budget) and bonf_d360, bonf_d1080 (n_certified, by_budget), level, alpha,
     n_cal equal the stored cc_s8_fs_levels_<tag>.json exactly; in the class-wise setting the same records (with kind, divisor,
     first_node of fs) equal the stored cc_s34_prior_threshold_<tag>.json per_seed[].levels.<name> (reals within 1e-12, the
     rest exact), and alpha, tau, alpha_class, n_cal equal the stored row.
  2. w = 1 equals A1.fixed_sequence_reject(p, o, L) (every seed, both settings, both levels).
  3. w = 0 contains A1.single_config_reject(p, e) (every seed, both settings, both levels).
  4. w != 1 equals S33.sgt_reject(p.ravel(), w0, G_chain)["rejected"], G_chain = the S33.sgt_graph() G with the rows of the
     chain-end nodes set to 0, w0 = the initial levels at node chain x 20 + lambda index: every seed at delta/3 with
     choose="lowest"; the first two plan seeds of the tag with the three rules at both levels. The final levels of the nodes
     that are not rejected are also compared (relative 1e-12, trap 3).
  5. the delta set contains the delta/3 set of the same w; every chain's initial levels sum to L (relative 1e-12).

Usage:  python scripts/20_analysis/cc_s36_fallback.py --tag sb_ts [--workers 2] [--checks-only] [--label X] [--seeds 0,1]
Outputs (created exclusively, never overwritten): <out-dir>/cc_s36_fallback_<tag>[_<label>].json and
<out-dir>/log_s36_fallback_<tag>[_<label>].txt. --checks-only writes nothing and prints no new value. CPU only (numpy / scipy),
one BLAS thread per process.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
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
import cc_s17_frontier_gap as S17  # noqa: E402  (frozen_state, module_hashes, seed_files, sha256_file, run_tasks, summ)
import cc_s21_fixed_only_grid as S21  # noqa: E402  (write_exclusive, interval_side, free_memory_gb, NO_LOSS_MARGIN)
import cc_s33_procedures as S33  # noqa: E402  (sgt_graph, sgt_reject, paired_summary, mask_string, full_chains)
import cc_s34_prior_threshold as S34  # noqa: E402  (class-wise path, deploy_tau, clean, pooled_block)

PLAN = "docs/03_protocols/06_audit_response_plan_v18.md section 2 (S36)"
PLAN_REL = "docs/03_protocols/06_audit_response_plan_v18.md"
PLAN_SHA256 = "3e8cbe30e01c072e43d9ac50316e27f4625a7f52fb02feaa9d1be72b4e6d2d5b"
AUDIT_REL = "docs/05_review/40_fable_audit_plan_v18.md"
AUDIT_SHA256 = "f2d65c0d6d07fff72cee59d1fc236ef599da465094cefdd7a34e71824caf211c"

# ---- tag registration (plan section 1: the five tags are registered here directly) ------------------------------------
TAG_SEEDS = {"q12_ts": list(range(20)), "sb_ts": list(range(20)), "mg_ts": list(range(20)),
             "q12_ts_cf": list(range(20, 30)), "sb_ts_cf": list(range(20, 40))}
TAG_INDEX = {"q12_ts": 0, "sb_ts": 1, "mg_ts": 2, "q12_ts_cf": 3, "sb_ts_cf": 4}
DATASET = {"q12_ts": "cc", "q12_ts_cf": "cc", "sb_ts": "sb", "sb_ts_cf": "sb", "mg_ts": "mg"}
MAIN_TAGS = ("q12_ts", "sb_ts", "mg_ts")

# ---- fixed definitions (plan section 2) -------------------------------------------------------------------------------
NC, NL = A1.N_CHAINS, A1.N_LAM                         # 18 chains x 20 lambda
L_JOINT = NC * NL                                      # 360
DELTA = A1.DELTA_FWER
BUDGETS = list(A1.BUDGETS)
RULE_BUDGET = 256
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
W_DESIGNATED = 0.5
TOL = 1e-12
SETTINGS = ("overall", "classwise")
LEVELS = {"d": {"label": "delta (nominal)", "L": DELTA / 18, "e": DELTA / 360, "fs": "fs_d18", "bonf": "bonf_d360"},
          "d3": {"label": "delta/3", "L": DELTA / 54, "e": DELTA / 1080, "fs": "fs_d54", "bonf": "bonf_d1080"}}
REFERENCES = {"fs_d18": ("fs", "d"), "bonf_d360": ("bonf", "d"), "fs_d54": ("fs", "d3"), "bonf_d1080": ("bonf", "d3")}
O_PRI = A1.primary_order(A1.LAMBDA_GRID)
NO_LOSS_MARGIN = S21.NO_LOSS_MARGIN
BODY_RULE_MIN = S34.BODY_RULE_MIN
SGT_RULES = ("lowest", "highest", "smallest_p")
assert NC == 18 and NL == 20 and NO_LOSS_MARGIN == -0.005 and BODY_RULE_MIN == 18
assert 20 * LEVELS["d3"]["e"] == LEVELS["d3"]["L"] and 20 * LEVELS["d"]["e"] == LEVELS["d"]["L"]
assert LEVELS["d3"]["L"] == S34.level_of("fs_d54") and LEVELS["d"]["L"] == S34.level_of("fs_d18")
assert LEVELS["d3"]["e"] == S34.level_of("bonf_d1080") and LEVELS["d"]["e"] == S34.level_of("bonf_d360")


def proc_name(w: float, lv: str) -> str:
    return f"fb_w{w:g}_{lv}"


PROCEDURES = [proc_name(w, lv) for lv in LEVELS for w in WEIGHTS]


def level_key(name: str) -> str:
    return REFERENCES[name][1] if name in REFERENCES else name.rsplit("_", 1)[1]


def ref_level(name: str) -> float:
    kind, lv = REFERENCES[name]
    return LEVELS[lv]["L"] if kind == "fs" else LEVELS[lv]["e"]


# ------------------------------------------------------------------------------------- the procedure (pure functions)
def init_levels(w: float, L: float, e: float, n_chains: int = NC, n_nodes: int = NL) -> np.ndarray:
    """Initial levels [C, H] by ORDER position: a(c, 0) = w L + (1 - w) e, a(c, t) = (1 - w) e. At w = 1 the head is exactly L and
    the rest exactly 0; at w = 0 every node is exactly e (1.0 x and + 0.0 are exact in floating point)."""
    w = float(w)
    if not 0.0 <= w <= 1.0:
        raise ValueError("w must lie in [0, 1]")
    a = np.full((n_chains, n_nodes), (1.0 - w) * e)
    a[:, 0] = w * L + (1.0 - w) * e
    return a


def fallback_reject(pvals, order, init):
    """Single pass per chain (plan 2.2). pvals [..., C, H] (original node positions), order a permutation of 0..H-1 along the
    last axis (as A1.fixed_sequence_reject), init [C, H] initial levels by ORDER position (broadcast over leading axes).

    At position t: l = init + r (r = 0 at the start); rejected iff l > 0 and p <= l (NaN never rejects); then r = l, otherwise
    r = 0 and the pass goes on. Returns (rejection mask, test level), both indexed by the ORIGINAL node positions."""
    p = np.asarray(pvals, dtype=float)
    o = np.broadcast_to(np.asarray(order), p.shape)
    if not np.issubdtype(o.dtype, np.integer):
        raise TypeError("order must be an integer array")
    H = p.shape[-1]
    if not np.array_equal(np.sort(o, axis=-1), np.broadcast_to(np.arange(H), p.shape)):
        raise ValueError("order must be a permutation of 0..H-1 along the last axis")
    a = np.broadcast_to(np.asarray(init, dtype=float), p.shape)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("initial levels must be finite and non-negative")
    p_ord = np.take_along_axis(p, o, axis=-1)
    rej_ord = np.zeros(p.shape, dtype=bool)
    lev_ord = np.empty(p.shape)
    r = np.zeros(p.shape[:-1])
    for t in range(H):
        ell = a[..., t] + r
        ok = (ell > 0) & (p_ord[..., t] <= ell)
        rej_ord[..., t] = ok
        lev_ord[..., t] = ell
        r = np.where(ok, ell, 0.0)
    rej = np.zeros(p.shape, dtype=bool)
    np.put_along_axis(rej, o, rej_ord, axis=-1)
    lev = np.empty(p.shape)
    np.put_along_axis(lev, o, lev_ord, axis=-1)
    return rej, lev


def node_levels(init, order) -> np.ndarray:
    """Initial levels placed at the node numbers chain x 20 + lambda index (flat [C*H]), for S33.sgt_reject."""
    w0 = np.zeros(np.asarray(init).shape)
    np.put_along_axis(w0, np.asarray(order), np.asarray(init, dtype=float), axis=-1)
    return w0.reshape(-1)


def chain_graph(order=None):
    """(G_chain, first, last): S33.sgt_graph()'s G with the rows of the chain-end nodes set to 0 (no edge between chains)."""
    G, first, last = S33.sgt_graph(order)
    Gc = G.copy()
    Gc[last, :] = 0.0
    return Gc, first, last


def chain_sum_rel_error(init, L: float) -> float:
    return float(np.max(np.abs(np.asarray(init).sum(-1) - L)) / L)


# ------------------------------------------------------------------------------------- comparison helper
def compare_tree(ours, stored, path: str, bad: list, tol: float = TOL) -> float:
    """Recursive comparison of JSON-ready values: same keys and lengths, reals within tol (tol 0 = exact), everything else
    exact. Returns the largest numeric difference seen."""
    if isinstance(stored, dict):
        if not isinstance(ours, dict) or set(ours) != set(stored):
            bad.append(f"{path}: keys {sorted(ours) if isinstance(ours, dict) else type(ours).__name__} vs stored "
                       f"{sorted(stored)}")
            return 0.0
        return max([compare_tree(ours[k], stored[k], f"{path}.{k}", bad, tol) for k in stored] + [0.0])
    if isinstance(stored, list):
        if not isinstance(ours, list) or len(ours) != len(stored):
            bad.append(f"{path}: list length differs")
            return 0.0
        return max([compare_tree(x, y, f"{path}[{i}]", bad, tol) for i, (x, y) in enumerate(zip(ours, stored))] + [0.0])
    if isinstance(stored, bool) or isinstance(ours, bool) or stored is None or ours is None or isinstance(stored, str):
        if type(ours) is not type(stored) or ours != stored:
            bad.append(f"{path}: {ours!r} vs stored {stored!r}")
        return 0.0
    if isinstance(stored, (int, float)) and isinstance(ours, (int, float)):
        if isinstance(stored, int) and isinstance(ours, int):
            if ours != stored:
                bad.append(f"{path}: {ours!r} vs stored {stored!r}")
            return 0.0
        dif = abs(float(ours) - float(stored))
        if not dif <= tol:
            bad.append(f"{path}: {ours!r} vs stored {stored!r}")
        return dif
    if ours != stored:
        bad.append(f"{path}: {ours!r} vs stored {stored!r}")
    return 0.0


# ------------------------------------------------------------------------------------- the family on one p array
def blocking(p, o, spec: dict, fs_mask, bonf_mask, masks: dict, lv: str) -> dict:
    """Plan 2.3 diagnostics (i) to (v) for one p array [18, 20] at one level."""
    L, e = spec["L"], spec["e"]
    p = np.asarray(p, dtype=float)
    head = p[np.arange(NC), o[:, 0]]
    head_blocked = ~(head <= L)
    any_e = (p <= e).any(1)
    chain_blocked = head_blocked & any_e
    w0 = masks[proc_name(0.0, lv)]
    out = {"n_chains_head_not_rejected": int(head_blocked.sum()), "n_heads_nan": int(np.isnan(head).sum()),
           "n_chains_blocked": int(chain_blocked.sum()),
           "chains_blocked": [A1.CHAIN_LABELS[c] for c in np.flatnonzero(chain_blocked)],
           "n_configs_bonf_not_fs": int((bonf_mask & ~fs_mask).sum()),
           "n_configs_fs_not_w0": int((fs_mask & ~w0).sum()), "by_weight": {}}
    n_fs, n_bonf = int(fs_mask.sum()), int(bonf_mask.sum())
    for w in WEIGHTS:
        m = masks[proc_name(w, lv)]
        n = int(m.sum())
        out["by_weight"][f"{w:g}"] = {"n_rejected": n, "n_minus_fs": n - n_fs, "n_not_in_fs": int((m & ~fs_mask).sum()),
                                      "n_fs_not_in_w": int((fs_mask & ~m).sum()), "n_minus_bonf": n - n_bonf,
                                      "n_not_in_bonf": int((m & ~bonf_mask).sum()),
                                      "n_bonf_not_in_w": int((bonf_mask & ~m).sum())}
    return out


def fallback_family(p, ref_masks: dict, sgt_rules: dict, where: str) -> dict:
    """The ten fallback masks of one p array [18, 20] with regressions 2 to 5. SystemExit on any failure."""
    o = O_PRI
    Gc, _first, _last = chain_graph(o)
    bad, masks, levels = [], {}, {}
    ck = {"n_w1_equal_fs": 0, "n_w0_contains_bonf": 0, "n_sgt_calls": {r: 0 for r in SGT_RULES},
          "n_sgt_nodes_level_compared": 0, "max_rel_level_diff_vs_sgt": 0.0, "max_chain_sum_rel_error": 0.0,
          "n_delta_contains_delta3": 0}
    pf = np.asarray(p, dtype=float).reshape(-1)
    for lv, spec in LEVELS.items():
        fs_mask, bonf_mask = ref_masks[spec["fs"]], ref_masks[spec["bonf"]]
        for w in WEIGHTS:
            name = proc_name(w, lv)
            init = init_levels(w, spec["L"], spec["e"])
            rel = chain_sum_rel_error(init, spec["L"])
            ck["max_chain_sum_rel_error"] = max(ck["max_chain_sum_rel_error"], rel)
            if not rel <= TOL:
                bad.append(f"(5) {name}: chain sum differs from L by {rel:.3e}")
            rej, lev = fallback_reject(p, o, init)
            if w == 1.0:
                if not np.array_equal(rej, A1.fixed_sequence_reject(p, o, spec["L"])):
                    bad.append(f"(2) {name} differs from A1.fixed_sequence_reject")
                ck["n_w1_equal_fs"] += 1
            if w == 0.0:
                if (A1.single_config_reject(p, spec["e"]) & ~rej).any():
                    bad.append(f"(3) {name} does not contain A1.single_config_reject(p, e)")
                ck["n_w0_contains_bonf"] += 1
            if w != 1.0:
                w0 = node_levels(init, o)
                for rule in sgt_rules.get(lv, ()):
                    r = S33.sgt_reject(pf, w0, Gc, choose=rule)
                    ck["n_sgt_calls"][rule] += 1
                    gm = np.asarray(r["rejected"]).reshape(NC, NL)
                    if not np.array_equal(gm, rej):
                        bad.append(f"(4) {name} differs from S33.sgt_reject (choose={rule}) at {int((gm != rej).sum())} nodes")
                        continue
                    keep = ~rej
                    gl = np.asarray(r["levels"]).reshape(NC, NL)[keep]
                    ol = lev[keep]
                    den = np.maximum(np.abs(ol), np.finfo(float).tiny)
                    rd = float(np.max(np.abs(gl - ol) / den)) if keep.any() else 0.0
                    ck["max_rel_level_diff_vs_sgt"] = max(ck["max_rel_level_diff_vs_sgt"], rd)
                    ck["n_sgt_nodes_level_compared"] += int(keep.sum())
                    if not rd <= TOL:
                        bad.append(f"(4) {name}: final levels of non-rejected nodes differ from S33.sgt_reject (choose={rule}) "
                                   f"by {rd:.3e} relative")
            masks[name], levels[name] = rej, lev
    for w in WEIGHTS:
        if (masks[proc_name(w, "d3")] & ~masks[proc_name(w, "d")]).any():
            bad.append(f"(5) w={w:g}: the delta/3 set is not contained in the delta set")
        ck["n_delta_contains_delta3"] += 1
    if bad:
        raise SystemExit(f"STRUCTURAL CHECK FAILED {where} (no output written): " + " | ".join(bad[:6]))
    blk = {lv: blocking(p, o, spec, ref_masks[spec["fs"]], ref_masks[spec["bonf"]], masks, lv) for lv, spec in LEVELS.items()}
    return {"masks": masks, "levels": levels, "blocking": blk, "checks": ck}


def _proc_record(name: str, mask, lev, certified, by) -> dict:
    w = float(name.split("_")[1][1:])
    lv = level_key(name)
    return {"w": w, "level_key": lv, "L": LEVELS[lv]["L"], "e": LEVELS[lv]["e"], "n_rejected": int(mask.sum()),
            "rejected": S33.mask_string(mask), "max_test_level": float(np.max(lev)), "n_full_chains": S33.full_chains(mask),
            "n_certified": len(certified), "chain_prefix_len": S34.chain_prefix(mask), "by_budget": by}


# ------------------------------------------------------------------------------------- the two settings
def analyse_overall(d, seed: int, st8: dict, sgt_rules: dict, checks_only: bool) -> dict:
    yc = np.asarray(d["y_cal"]).astype(int)
    n_cal = len(yc)
    pc, pt = np.asarray(d["p_exact_cal"]), np.asarray(d["p_exact_test"])
    yt = np.asarray(d["y_test"]).astype(int)
    alpha = A1.alpha_from_dev(d)
    bad = []
    if alpha != st8["alpha"]:
        bad.append(f"alpha {alpha!r} vs stored {st8['alpha']!r}")
    if n_cal != st8["n_cal"]:
        bad.append(f"n_cal {n_cal} vs stored {st8['n_cal']}")
    acc, err, cost = A1.config_decisions(pc, yc, A1.SEED_CAL, seed)
    m, k = acc.sum(-1), err.sum(-1)
    del acc, err
    p = A1.binom_pvalues(k, m, alpha)

    def deploy(mask):
        return A1.select_and_deploy(mask, m, n_cal, cost, pt, yt, seed, alpha)

    refs, ref_masks = {}, {}
    for name, (kind, _lv) in REFERENCES.items():
        level = ref_level(name)
        mask = A1.fixed_sequence_reject(p, O_PRI, level) if kind == "fs" else A1.single_config_reject(p, level)
        certified, by = deploy(mask)
        rec = {"level": level, "n_certified": len(certified), "by_budget": by}
        if kind == "fs":
            rec["chain_prefix_len"] = S34.chain_prefix(mask)
        compare_tree(S34.clean(rec), st8["procedures"][name], f"overall.{name}", bad, tol=0.0)
        ref_masks[name] = mask
        refs[name] = {**rec, "n_rejected": int(mask.sum()), "rejected": S33.mask_string(mask),
                      "n_full_chains": S33.full_chains(mask)}
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} overall vs stored S8 (no output written): " + " | ".join(bad[:6]))
    fam = fallback_family(p, ref_masks, sgt_rules, f"seed {seed} overall")
    if checks_only:
        return {"checks": fam["checks"]}
    procs = {}
    for name in PROCEDURES:
        certified, by = deploy(fam["masks"][name])
        procs[name] = _proc_record(name, fam["masks"][name], fam["levels"][name], certified, by)
    row = {"alpha": alpha, "n_cal": n_cal, "n_test": int(len(yt)), "references": refs, "procedures": procs,
           "blocking": fam["blocking"]}
    return {"row": row, "checks": fam["checks"]}


def analyse_classwise(d, seed: int, st34: dict, sgt_rules: dict, checks_only: bool) -> dict:
    pc, yc = np.asarray(d["p_exact_cal"]), np.asarray(d["y_cal"]).astype(int)
    pt, yt = np.asarray(d["p_exact_test"]), np.asarray(d["y_test"]).astype(int)
    pdev, ydev = np.asarray(d["p_exact_dev"]), np.asarray(d["y_dev"]).astype(int)
    n_cal = len(yc)
    alpha = A1.alpha_from_dev(d)
    tau = S34.dev_prior(ydev)
    alpha_y = S34.class_targets_tau(pdev, ydev, tau)
    bad = []
    compare_tree(alpha, st34["alpha"], "classwise.alpha", bad, tol=0.0)
    compare_tree(tau, st34["tau"], "classwise.tau", bad, tol=0.0)
    compare_tree(S34.clean({str(y): alpha_y[i] for i, y in enumerate(S34.CLASSES)}), st34["alpha_class"],
                 "classwise.alpha_class", bad)
    compare_tree(n_cal, st34["n_cal"], "classwise.n_cal", bad, tol=0.0)
    acc, err, cost, _pred = S34.config_decisions_tau(pc, yc, A1.SEED_CAL, seed, tau)
    m, k, my, ky = S34.class_counts(acc, err, yc)
    del acc, err, _pred
    p, P = S34.iu_pvalues(my, ky, alpha_y)
    cache = {}

    def deploy(mask):
        return S34.deploy_tau(mask, m, n_cal, cost, pt, yt, seed, alpha, tau, alpha_y, cache)

    refs, ref_masks = {}, {}
    mx = 0.0
    for name, (kind, _lv) in REFERENCES.items():
        mask = S34.certify(p, name, O_PRI)
        certified, by = deploy(mask)
        rec = {"level": S34.level_of(name), "kind": kind, "divisor": S34.LEVELS[name][1], "n_certified": len(certified)}
        if kind == "fs":
            rec["chain_prefix_len"] = S34.chain_prefix(mask)
            rec["first_node"] = S34.first_node_report(mask, p, P, my, alpha_y, O_PRI)
        rec["by_budget"] = by
        rec = S34.clean(rec)
        mx = max(mx, compare_tree(rec, st34["levels"][name], f"classwise.{name}", bad))
        ref_masks[name] = mask
        refs[name] = {**rec, "n_rejected": int(mask.sum()), "rejected": S33.mask_string(mask),
                      "n_full_chains": S33.full_chains(mask)}
    if bad:
        raise SystemExit(f"REGRESSION FAILED seed {seed} classwise vs stored S34 (no output written): " + " | ".join(bad[:6]))
    fam = fallback_family(p, ref_masks, sgt_rules, f"seed {seed} classwise")
    fam["checks"]["max_abs_diff_vs_stored_s34"] = mx
    if checks_only:
        return {"checks": fam["checks"]}
    procs = {}
    for name in PROCEDURES:
        certified, by = deploy(fam["masks"][name])
        procs[name] = S34.clean(_proc_record(name, fam["masks"][name], fam["levels"][name], certified, by))
    row = {"alpha": alpha, "tau": tau, "alpha_class": {str(y): alpha_y[i] for i, y in enumerate(S34.CLASSES)},
           "alpha_zero_class": bool(any(a is None or a == 0 for a in alpha_y)), "n_cal": n_cal, "n_test": int(len(yt)),
           "n_heads_nan_d3": int(np.isnan(p[np.arange(NC), O_PRI[:, 0]]).sum()),
           "references": refs, "procedures": procs, "blocking": fam["blocking"]}
    return {"row": row, "checks": fam["checks"]}


def sgt_rules_for(tag: str, seed: int) -> dict:
    """Regression 4 coverage: every seed at delta/3 with 'lowest'; the first two plan seeds of the tag with the three rules at
    both levels."""
    if seed in TAG_SEEDS[tag][:2]:
        return {"d3": SGT_RULES, "d": SGT_RULES}
    return {"d3": ("lowest",), "d": ()}


# ------------------------------------------------------------------------------------- worker task
def seed_task(t: dict) -> dict:
    t0 = time.time()
    d = np.load(t["dump"])
    seed = int(d["seed"])
    if seed != t["seed"]:
        raise SystemExit(f"seed field {seed} differs from task seed {t['seed']}")
    ov = analyse_overall(d, seed, t["stored_s8"], t["sgt_rules"], t["checks_only"])
    cw = analyse_classwise(d, seed, t["stored_s34"], t["sgt_rules"], t["checks_only"])
    out = {"seed": seed, "checks": {"overall": ov["checks"], "classwise": cw["checks"]},
           "sgt_rules": {k: list(v) for k, v in t["sgt_rules"].items()}, "elapsed_sec": round(time.time() - t0, 2),
           "peak_rss_mb": peak_rss_mb()}
    if not t["checks_only"]:
        out.update({"overall": ov["row"], "classwise": cw["row"]})
    return out


# ------------------------------------------------------------------------------------- summaries
def _rec(row: dict, setting: str, name: str) -> dict:
    blk = row[setting]
    return blk["references"][name] if name in REFERENCES else blk["procedures"][name]


def _cov0(x):
    return x["test_cov"] if x is not None else 0.0


def budget_block(rows: list, setting: str, name: str) -> dict:
    out = {}
    for B in BUDGETS:
        pairs = [(r, _rec(r, setting, name)["by_budget"].get(str(B))) for r in rows]
        dep = [(r, x) for r, x in pairs if x is not None]
        cnt = {}
        for _r, x in dep:
            cnt[x["policy"]] = cnt.get(x["policy"], 0) + 1
        blk = {"deployed_seeds": len(dep), "undeployed_seeds": [r["seed"] for r, x in pairs if x is None],
               "selection_counts": cnt, "n_ladder_deployed": int(cnt.get("ladder", 0)),
               "test_cov_all_seeds_undeployed_as_0": S17.summ([_cov0(x) for _r, x in pairs]),
               "test_cov_deployed_seeds": S17.summ([x["test_cov"] for _r, x in dep]),
               "n_test_risk_at_or_below_alpha": int(sum(x["test_risk"] is not None and x["test_risk"] <= r[setting]["alpha"]
                                                        for r, x in dep)),
               "n_test_risk_undefined": int(sum(x["test_risk"] is None for _r, x in dep))}
        if setting == "classwise":
            drecs = [x for _r, x in dep]
            blk["n_both_class_risks_at_or_below_target"] = int(sum(bool(x["both_classes_held"]) for x in drecs))
            blk["n_deployments_with_undefined_class_risk"] = int(sum(bool(x["class_risk_undefined"]) for x in drecs))
            blk["pooled"] = S34.pooled_block(drecs)
        out[str(B)] = blk
    return out


def paired_block(rows: list, setting: str, name: str, ref: str) -> dict:
    out = {}
    for B in BUDGETS:
        xs = [(_rec(r, setting, name)["by_budget"].get(str(B)), _rec(r, setting, ref)["by_budget"].get(str(B))) for r in rows]
        out[str(B)] = {"all_seeds": S33.paired_summary([_cov0(a) - _cov0(b) for a, b in xs]),
                       "both_deployed": S33.paired_summary([a["test_cov"] - b["test_cov"] for a, b in xs
                                                            if a is not None and b is not None]),
                       "n_seeds_same_configuration": int(sum(
                           (a is None and b is None) or (a is not None and b is not None and
                                                         (a["policy"], a["lambda"], a["dshot"]) ==
                                                         (b["policy"], b["lambda"], b["dshot"])) for a, b in xs))}
    return out


def blocking_summary(rows: list, setting: str, lv: str) -> dict:
    per = [r[setting]["blocking"][lv] for r in rows]
    out = {k: S17.summ([x[k] for x in per]) for k in ("n_chains_head_not_rejected", "n_heads_nan", "n_chains_blocked",
                                                      "n_configs_bonf_not_fs", "n_configs_fs_not_w0")}
    out["n_seeds_with_blocked_chain"] = int(sum(x["n_chains_blocked"] > 0 for x in per))
    out["n_seeds_with_head_not_rejected"] = int(sum(x["n_chains_head_not_rejected"] > 0 for x in per))
    out["by_weight"] = {f"{w:g}": {k: S17.summ([x["by_weight"][f"{w:g}"][k] for x in per])
                                   for k in ("n_rejected", "n_minus_fs", "n_not_in_fs", "n_fs_not_in_w", "n_minus_bonf",
                                             "n_not_in_bonf", "n_bonf_not_in_w")} for w in WEIGHTS}
    out["per_seed"] = {str(r["seed"]): {k: x[k] for k in ("n_chains_head_not_rejected", "n_heads_nan", "n_chains_blocked",
                                                          "n_configs_bonf_not_fs", "n_configs_fs_not_w0")}
                       for r, x in zip(rows, per)}
    return out


def _lower_end(ps: dict):
    """Lower end of a paired summary: the interval's lower end, or the common value when every difference is equal."""
    if ps.get("ci95_t") is not None:
        return float(ps["ci95_t"][0]), "interval"
    if ps.get("status", "").startswith("all seeds"):
        return float(ps["mean"]), "every seed the same difference"
    return None, ps.get("status")


def rule_inputs(summary: dict, tag: str) -> dict:
    """Per-tag inputs of R36-2, R36-3, R36-4 (B = 256, delta/3); the three-task readings are made by cc_s36_s38_doc.py."""
    b = str(RULE_BUDGET)
    cw = summary["classwise"]["procedures"]
    cr = summary["classwise"]["references"]
    dep0 = cw[proc_name(0.0, "d3")]["by_budget"][b]["deployed_seeds"]
    dfs = cr["fs_d54"]["by_budget"][b]["deployed_seeds"]
    dbf = cr["bonf_d1080"]["by_budget"][b]["deployed_seeds"]
    ps = summary["overall"]["procedures"][proc_name(W_DESIGNATED, "d3")]["difference_vs_fs"][b]["all_seeds"]
    low, low_src = _lower_end(ps)
    return {"tag": tag, "used_in_rules": tag in MAIN_TAGS, "budget": RULE_BUDGET, "level": "d3",
            "R36_2": {"fb_w0_d3_deployed_seeds": dep0, "fs_d54_deployed_seeds": dfs, "bonf_d1080_deployed_seeds": dbf,
                      "max_reference": max(dfs, dbf), "holds": bool(dep0 >= max(dfs, dbf)),
                      "bonf_part_structural": True},
            "R36_3": {"fb_w0_d3_deployed_seeds": dep0, "min_required": BODY_RULE_MIN, "holds": bool(dep0 >= BODY_RULE_MIN)},
            "R36_4": {"procedure": proc_name(W_DESIGNATED, "d3"), "reference": "fs_d54", "all_seeds": ps,
                      "both_deployed": summary["overall"]["procedures"][proc_name(W_DESIGNATED, "d3")]["difference_vs_fs"][b][
                          "both_deployed"],
                      "interval_side": ps.get("interval_side"), "lower_end": low, "lower_end_source": low_src,
                      "margin": NO_LOSS_MARGIN, "does_not_lower": bool(low is not None and low > NO_LOSS_MARGIN)}}


def stored_s33_block(blob: dict) -> dict:
    out = {}
    for name in S33.PROCEDURES:
        s = blob["summary"]["procedures"][name]
        out[name] = {k: s[k] for k in ("level_key", "reference_fs", "reference_bonf", "mean_n_rejected", "by_budget",
                                       "difference_vs_fs", "difference_vs_bonf") if k in s}
    return out


def summarise(rows: list, tag: str, s33_blob) -> dict:
    out = {"n_seeds": len(rows), "seeds": [r["seed"] for r in rows]}
    for setting in SETTINGS:
        blk = {"references": {}, "procedures": {}, "blocking": {}}
        for name in REFERENCES:
            lv = level_key(name)
            x = {"level_key": lv, "level": ref_level(name),
                 "mean_n_rejected": S17.summ([r[setting]["references"][name]["n_rejected"] for r in rows]),
                 "n_seeds_with_certified": int(sum(r[setting]["references"][name]["n_certified"] > 0 for r in rows)),
                 "by_budget": budget_block(rows, setting, name)}
            if REFERENCES[name][0] == "fs":
                x["difference_vs_bonf"] = paired_block(rows, setting, name, LEVELS[lv]["bonf"])
                x["n_seeds_with_full_chain"] = int(sum(r[setting]["references"][name]["n_full_chains"] > 0 for r in rows))
            blk["references"][name] = x
        for name in PROCEDURES:
            lv = level_key(name)
            recs = [r[setting]["procedures"][name] for r in rows]
            blk["procedures"][name] = {
                "w": recs[0]["w"] if recs else None, "level_key": lv, "L": LEVELS[lv]["L"], "e": LEVELS[lv]["e"],
                "mean_n_rejected": S17.summ([x["n_rejected"] for x in recs]),
                "n_seeds_with_certified": int(sum(x["n_certified"] > 0 for x in recs)),
                "n_seeds_with_full_chain": int(sum(x["n_full_chains"] > 0 for x in recs)),
                "max_test_level": max(x["max_test_level"] for x in recs) if recs else None,
                "by_budget": budget_block(rows, setting, name),
                "difference_vs_fs": paired_block(rows, setting, name, LEVELS[lv]["fs"]),
                "difference_vs_bonf": paired_block(rows, setting, name, LEVELS[lv]["bonf"])}
        for lv in LEVELS:
            blk["blocking"][lv] = blocking_summary(rows, setting, lv)
        out[setting] = blk
    out["stored_s33"] = stored_s33_block(s33_blob) if s33_blob is not None else None
    out["rule_inputs"] = rule_inputs(out, tag)
    return out


# ------------------------------------------------------------------------------------- driver helpers (shared by S36 to S38)
def thread_env() -> dict:
    return {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def check_plan() -> str:
    got = S17.sha256_file(ROOT / PLAN_REL)
    if got != PLAN_SHA256:
        raise SystemExit(f"REFUSED: plan file SHA-256 {got} differs from the embedded {PLAN_SHA256}")
    return got


def audit_sha() -> str | None:
    p = ROOT / AUDIT_REL
    return S17.sha256_file(p) if p.exists() else None


def check_frozen(when: str) -> dict:
    fz = S17.frozen_state()
    if not all(v["match"] for v in fz.values()):
        raise SystemExit(f"{when}: a frozen file differs from the D21 hash: "
                         + ", ".join(k for k, v in fz.items() if not v["match"]))
    return fz


def stored_rows(path: Path, seeds: list):
    if not path.exists():
        raise SystemExit(f"REFUSED: stored input {path} is missing")
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = {int(r["seed"]): r for r in blob["per_seed"]}
    if sorted(rows) != list(seeds):
        raise SystemExit(f"REFUSED: stored seeds {sorted(rows)} in {path.name} differ from the plan {list(seeds)}")
    return blob, rows


def parse_seeds(arg, plan_seeds: list, label, checks_only: bool) -> list:
    """--seeds: a comma-separated subset of the plan seeds; a partial run needs --label (nothing is written with --checks-only)."""
    if arg is None:
        return list(plan_seeds)
    if label is None and not checks_only:
        raise SystemExit("REFUSED: --seeds is a partial run and needs --label (or --checks-only)")
    try:
        seeds = sorted({int(x) for x in str(arg).split(",") if x.strip() != ""})
    except ValueError:
        raise SystemExit(f"REFUSED: --seeds {arg!r} is not a comma-separated list of integers")
    if not seeds or any(s not in plan_seeds for s in seeds):
        raise SystemExit(f"REFUSED: --seeds {seeds} must be a non-empty subset of the plan seeds {plan_seeds}")
    return seeds


def open_log(path: Path | None):
    """Logger that prints and, unless path is None, appends to a log file created exclusively."""
    fh = None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fh = open(path, "x", encoding="utf-8")
        except FileExistsError:
            raise SystemExit(f"REFUSED: log {path} already exists")

    def log(msg: str):
        print(msg, flush=True)
        if fh is not None:
            fh.write(msg + "\n")
            fh.flush()
    log.close = (lambda: fh.close()) if fh is not None else (lambda: None)
    return log


def run_seed_tasks(fn, tasks: list, workers: int, log, line) -> dict:
    """S17.run_tasks pattern (inline when workers <= 1, otherwise a process pool cancelled on any failure) with one log line per
    finished task from line(result, i, n, elapsed). Results keyed by the task's "seed"."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    res, t0 = {}, time.time()

    def done(t, r):
        res[t["seed"]] = r
        log(line(r, len(res), len(tasks), time.time() - t0))

    if workers <= 1:
        for t in tasks:
            done(t, fn(t))
        return res
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        futs = {ex.submit(fn, t): t for t in tasks}
        for f in as_completed(futs):
            done(futs[f], f.result())
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    return res


def peak_rss_mb():
    """Peak working set of this process in MB (psutil; None when unavailable)."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20, 1)
    except Exception:
        return None


def clean(o, counter=None):
    """JSON-ready copy: numpy scalars to Python, non-finite floats to None (counted), tuples to lists."""
    if counter is None:
        counter = [0]
    if isinstance(o, dict):
        return {str(k): clean(v, counter) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v, counter) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if not math.isfinite(f):
            counter[0] += 1
            return None
        return f
    return o


def base_provenance(script_file: str, script_sha: str, plan_sha: str, t_start: str, t0: float, argv, workers: int, mem0,
                    fz0: dict, fz1: dict) -> dict:
    mh = S17.module_hashes()
    mh["sha256"][Path(script_file).name] = script_sha
    return {"script": f"scripts/20_analysis/{Path(script_file).name}", "script_sha256": script_sha,
            "created": _dt.datetime.now().isoformat(timespec="seconds"), "started": t_start,
            "command_line": [Path(sys.executable).name, f"scripts/20_analysis/{Path(script_file).name}"]
                            + (list(argv) if argv is not None else sys.argv[1:]),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "thread_env": thread_env(), "workers": workers, "free_memory_gb_at_start": mem0,
            "plan_sha256": plan_sha, "plan_sha256_embedded": PLAN_SHA256, "audit_sha256": audit_sha(),
            "audit_sha256_embedded": AUDIT_SHA256, "modules": mh,
            "frozen_files": {"before": fz0, "after": fz1, "all_equal_D21_before_and_after": True},
            "elapsed_sec": round(time.time() - t0, 1)}


def final_guard(script_file: str, script_sha: str) -> dict:
    fz1 = check_frozen("ABORT (no output written)")
    if S17.sha256_file(Path(script_file)) != script_sha or S17.sha256_file(ROOT / PLAN_REL) != PLAN_SHA256:
        raise SystemExit("ABORT (no output written): the script or the plan changed during the run")
    return fz1


# ------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description="S36: weighted fallback allocation, overall and class-wise certification")
    ap.add_argument("--tag", required=True, choices=sorted(TAG_SEEDS))
    ap.add_argument("--results-dir", default=str(RESULTS), help="dumps (instances/) and the stored S8, S33, S34 results")
    ap.add_argument("--out-dir", default=str(RESULTS), help="where the JSON and the log are written (never overwritten)")
    ap.add_argument("--workers", type=int, default=2, help="processes over the independent seeds (at most 4)")
    ap.add_argument("--min-free-gb", type=float, default=1.0, help="refuse to start with less free memory than this")
    ap.add_argument("--label", default=None, help="letters and digits appended to the output names (repeated or partial run)")
    ap.add_argument("--seeds", default=None, help="comma-separated subset of the plan seeds (needs --label or --checks-only)")
    ap.add_argument("--checks-only", action="store_true",
                    help="regression and structural checks 1 to 5 only; nothing new is printed and nothing is written")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tag, rd, od = a.tag, Path(a.results_dir), Path(a.out_dir)
    if a.label is not None and not re.fullmatch(r"[A-Za-z0-9]+", a.label):
        raise SystemExit("--label must be letters and digits")
    if not 1 <= a.workers <= 4:
        raise SystemExit("REFUSED: 1 to 4 worker processes")
    plan_seeds = list(TAG_SEEDS[tag])
    seeds = parse_seeds(a.seeds, plan_seeds, a.label, a.checks_only)
    stem = tag + (f"_{a.label}" if a.label else "")
    out_path = od / f"cc_s36_fallback_{stem}.json"
    log_path = od / f"log_s36_fallback_{stem}.txt"
    if not a.checks_only:
        for pth in (out_path, log_path):
            if pth.exists():
                raise SystemExit(f"REFUSED: output {pth} already exists")
    plan_sha = check_plan()
    fz0 = check_frozen("REFUSED")
    script_sha = S17.sha256_file(Path(__file__))
    dumps = S17.seed_files(rd / "instances", tag)
    if sorted(dumps) != plan_seeds:
        raise SystemExit(f"REFUSED: dump seeds {sorted(dumps)} differ from the plan {plan_seeds}")
    paths = {"s8": rd / f"cc_s8_fs_levels_{tag}.json", "s34": rd / f"cc_s34_prior_threshold_{tag}.json",
             "s33": rd / f"cc_s33_procedures_{tag}.json"}
    _b8, s8_rows = stored_rows(paths["s8"], plan_seeds)
    _b34, s34_rows = stored_rows(paths["s34"], plan_seeds)
    s33_blob, _r33 = stored_rows(paths["s33"], plan_seeds)
    mem0 = S21.free_memory_gb()
    if mem0 is not None and mem0 < a.min_free_gb:
        raise SystemExit(f"REFUSED: free memory {mem0} GB is below --min-free-gb {a.min_free_gb}")
    log = open_log(None if a.checks_only else log_path)
    try:
        t0 = time.time()
        t_start = _dt.datetime.now().isoformat(timespec="seconds")
        log(f"S36 [{tag}] seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}) | workers={a.workers} threads={thread_env()} | free "
            f"memory {mem0} GB | plan SHA-256 matches | frozen files match | "
            f"{'CHECKS ONLY' if a.checks_only else ('PARTIAL run' if seeds != plan_seeds else 'full run')} | start {t_start}")
        tasks = [{"h": "-", "seed": s, "dump": str(dumps[s]), "checks_only": a.checks_only, "sgt_rules": sgt_rules_for(tag, s),
                  "stored_s8": {"alpha": s8_rows[s]["alpha"], "n_cal": s8_rows[s]["n_cal"],
                                "procedures": {n: s8_rows[s]["procedures"][n] for n in REFERENCES}},
                  "stored_s34": {"alpha": s34_rows[s]["alpha"], "tau": s34_rows[s]["tau"],
                                 "alpha_class": s34_rows[s]["alpha_class"], "n_cal": s34_rows[s]["n_cal"],
                                 "levels": {n: s34_rows[s]["levels"][n] for n in REFERENCES}}} for s in seeds]
        res = run_seed_tasks(seed_task, tasks, a.workers, log,
                             lambda r, i, n, el: (f"  seed {r['seed']:2d} done ({i}/{n}, {el:.0f}s; seed {r['elapsed_sec']:.0f}s, "
                                                  f"peak working set {r['peak_rss_mb']} MB)"))
        rows = [res[s] for s in seeds]
        # ---- every per-seed regression and structural check has passed (a failed check raised before this line)
        ck = {st: [r["checks"][st] for r in rows] for st in SETTINGS}
        n_calls = {st: {rule: int(sum(c["n_sgt_calls"][rule] for c in ck[st])) for rule in SGT_RULES} for st in SETTINGS}
        regression = {
            "1_references_equal_stored": {
                "overall": {"stored_file": paths["s8"].name, "procedures": list(REFERENCES),
                            "compared": "level, n_certified, chain_prefix_len (fs), by_budget (every key) per seed; alpha, n_cal",
                            "exact": True, "n_seeds": len(rows), "pass": True},
                "classwise": {"stored_file": paths["s34"].name, "procedures": list(REFERENCES),
                              "compared": "per_seed[].levels.<name>: level, kind, divisor, n_certified, chain_prefix_len and "
                                          "first_node (fs), by_budget (every key); alpha, tau, alpha_class, n_cal",
                              "tolerance_reals": TOL, "max_abs_diff": max(c["max_abs_diff_vs_stored_s34"] for c in ck["classwise"]),
                              "n_seeds": len(rows), "pass": True}},
            "2_w1_equals_A1_fixed_sequence": {"n_comparisons": int(sum(c["n_w1_equal_fs"] for st in SETTINGS for c in ck[st])),
                                              "exact": True, "pass": True},
            "3_w0_contains_bonferroni": {"n_comparisons": int(sum(c["n_w0_contains_bonf"] for st in SETTINGS for c in ck[st])),
                                         "pass": True},
            "4_equals_S33_sgt_reject_without_inter_chain_edges": {
                "n_calls": n_calls, "coverage": "delta/3: every seed with 'lowest'; the first two plan seeds of the tag with "
                                                "the three rules at both levels",
                "three_rule_seeds": [s for s in seeds if s in plan_seeds[:2]],
                "levels_of_non_rejected_nodes_max_rel_diff": max(c["max_rel_level_diff_vs_sgt"] for st in SETTINGS
                                                                 for c in ck[st]),
                "n_level_nodes_compared": int(sum(c["n_sgt_nodes_level_compared"] for st in SETTINGS for c in ck[st])),
                "tolerance_levels_relative": TOL, "pass": True},
            "5_delta_contains_delta3_and_chain_sums": {
                "n_comparisons": int(sum(c["n_delta_contains_delta3"] for st in SETTINGS for c in ck[st])),
                "max_chain_sum_rel_error": max(c["max_chain_sum_rel_error"] for st in SETTINGS for c in ck[st]),
                "tolerance": TOL, "pass": True},
            "n_seeds": len(rows), "seeds": seeds}
        log(f"  PASS regression 1 (S8 exact, S34 within 1e-12), 2, 3, 4 (sgt calls {n_calls}), 5 for {len(rows)} seeds x "
            f"{len(SETTINGS)} settings")
        if a.checks_only:
            log(f"checks only: all checks pass ({time.time() - t0:.1f}s); nothing new printed, nothing written")
            return {"regression": regression}
        summary = summarise(rows, tag, s33_blob)
        fz1 = final_guard(__file__, script_sha)
        prov = base_provenance(__file__, script_sha, plan_sha, t_start, t0, argv, a.workers, mem0, fz0, fz1)
        prov["stored_file_sha256"] = {p.name: S17.sha256_file(p) for p in paths.values()}
        prov["dumps_sha256"] = {dumps[s].name: S17.sha256_file(dumps[s]) for s in seeds}
        config = {
            "tag": tag, "dataset": DATASET[tag], "g": TAG_INDEX[tag], "plan": PLAN, "audit": AUDIT_REL, "seeds": seeds,
            "partial": seeds != plan_seeds,
            "role": ("main tag: descriptive values on the already opened calibration and test splits" if tag in MAIN_TAGS
                     else "new-seed tag: table only, not used in the rules"),
            "purpose": "descriptive computation; the main procedure (fs_d54) and the manuscript values are not changed by any "
                       "result (plan section 0)",
            "levels": LEVELS, "weights": list(WEIGHTS), "designated_weight": W_DESIGNATED, "procedures": PROCEDURES,
            "references": {n: {"kind": v[0], "level_key": v[1], "level": ref_level(n)} for n, v in REFERENCES.items()},
            "definition": "a(c,0) = w L + (1-w) e, a(c,t) = (1-w) e; one pass per chain in the lambda-descending order; level "
                          "l = a + r, reject iff l > 0 and p <= l (NaN never rejects), then r = l, else r = 0",
            "settings": {"overall": "A1.config_decisions -> A1.binom_pvalues -> A1.select_and_deploy (S8 setting)",
                         "classwise": "S34.seed_task call order at tau = dev prior, class-wise targets, intersection-union "
                                      "p-values, S34.deploy_tau (S34 setting)"},
            "blocking": "(i) heads not rejected at L (NaN heads included, counted apart), (ii) of those with some p <= e, "
                        "(iii) bonf and not fs, (iv) fs and not fb_w0, (v) per weight: count difference and set difference "
                        "against fs and bonf of the same level",
            "budgets": BUDGETS, "rule_budget": RULE_BUDGET, "delta": DELTA,
            "coverage_convention": "test coverage over all seeds with 0 where nothing is deployed (main value) and over the "
                                   "deployed seeds; paired differences over all seeds and over the seeds deployed by both; sd 0 "
                                   "-> no interval",
            "rejected_string": "360 characters in node order chain x 20 + lambda index ('1' = rejected)",
            "stored_s33": "summary blocks of results/cc_s33_procedures_<tag>.json copied (not recomputed)"}
        cnt = [0]
        out = clean({"config": config, "provenance": prov, "regression": regression, "summary": summary, "per_seed": rows},
                    cnt)
        out["provenance"]["non_finite_values_converted_to_null"] = cnt[0]
        S21.write_exclusive(out_path, out)
        ri = summary["rule_inputs"]
        log(f"  R36 inputs (B=256, delta/3): class-wise fb_w0_d3 deployed {ri['R36_2']['fb_w0_d3_deployed_seeds']} "
            f"(fs_d54 {ri['R36_2']['fs_d54_deployed_seeds']}, bonf_d1080 {ri['R36_2']['bonf_d1080_deployed_seeds']}); "
            f"overall fb_w0.5_d3 - fs_d54 {ri['R36_4']['interval_side']}")
        log(f"wrote {out_path} ({out['provenance']['elapsed_sec']}s)")
        return out
    finally:
        log.close()


if __name__ == "__main__":
    main()
