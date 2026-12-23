"""E3: separate the fixed-shot-record path from the record-regeneration path.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 6 (E3).  Reviewer item M3 / P1-3.

What this answers
-----------------
`run_resolution.py` re-seeds the stream for every sub-run count R and draws `shots // R` shots per
sub-run, so a different shot record backs every R (`run_resolution.py:60-61`).  The margin AUROC
therefore moved with R (seed-pooled 0.792 at R=8 to 0.822 at R=32), and v01 read that 0.031 spread
as "pure measurement variation".  It is not: R and the record realisation change together and the
six points are not independent repeats of anything.  This script builds the paths that do separate
the pieces, and reports each one as its own number.

  path A   fixed record.  One record per (seed, split) at n_chunks=128 (8 shots per sub-run); every
           R in the grid is obtained by summing 128//R adjacent sub-runs.  `counts` and `p_hat` are
           then the same array for every R, so `margin`, `confidence`, `neg_entropy` and
           `neg_var_Z` must be bit-identical across R -- acceptance is max absolute error 0.
           `repeat_consensus` does move with R, and on this path that movement is the R effect
           alone, with the record held fixed.
  path A'  assignment variation.  Same fixed record, but the 128 sub-runs are randomly permuted
           before grouping, rho = 1..20 times; the spread of the consensus AUROC over permutations
           is a book-keeping sensitivity, not an R effect.  The permutation acts on 8-shot sub-run
           bundles, never on individual shots, and at R=128 it cannot change consensus at all
           (sub-runs map 1:1 to groups and a majority vote ignores order), so the R=128 row is a
           structural zero and is used as a check.
  path B   regeneration (the existing behaviour).  Re-measured here under the convention of
           `run_resolution_devselect.py` (validation record drawn first) and checked against the
           stored files.  Its spread over R is reported as "a difference observed in one run in
           which R and the record changed together", never as an estimate of variation.
  path C   repeat structure.  M = 20 independent records from one fixed model and one fixed
           `p_exact`, every R applied inside each record.  The R effect is then a paired difference
           inside a record and the record-realisation variation is the across-record standard
           deviation at fixed R.  Separating those two is what path B cannot do.

Correctness basis
-----------------
AUROC needs a `correct` vector, and which record produced the prediction matters as soon as records
are regenerated.  Every block carries `correct_basis` (section 2.6 vocabulary) plus a note:

  path A, A'   `counts@1024`      -- the one fixed record; identical for every R by construction.
  path B       `counts@1024`      -- the R-specific regenerated record, so the basis itself moves
                                     with R; `correct_basis_note` says so.
  path C       `counts@rep<j>`    -- record j's own shot aggregate, per section 6.
  path C (2nd) `p_exact`          -- the fixed infinite-shot argmax, reported in a separate block
                                     (`basis_p_exact`); the two bases are never mixed in one column.

Random streams (declared, disjoint from the existing ones)
----------------------------------------------------------
  path A / A' record   default_rng(70_000 + seed)
  path A' permutation  default_rng(75_000 + seed)
  path A boot_stability default_rng(76_000 + seed)        (re-seeded per R, invariance check only)
  path B               default_rng(10_000 + seed)         (unchanged, reproduces the stored files)
  path C record j      default_rng(80_000 + 1000 * seed + j)

Nothing pre-existing is modified: `sample_shots` is reused verbatim, this file only adds the
aggregation, the permutation variant and the repeat loop.

Usage (qja env):
  python scripts/10_experiments/p1_e3_shot_record.py --seeds 0 --m-records 4 --n-perm 5 \
      --tag smoke
  python scripts/10_experiments/p1_e3_shot_record.py --seeds 0 1 2 3 4 --tag p1_e3_main
Outputs:
  results/p1_e3_shot_record[_<tag>].json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402

R_GRID = (4, 8, 16, 32, 64, 128)
BASE_CHUNKS = 128             # finest grid point; every R in R_GRID divides it
DIST_SIGNALS = ("margin", "confidence", "neg_entropy", "neg_var_Z")

STREAMS = {
    "path_A_record": "default_rng(70_000 + seed)",
    "path_A_prime_permutation": "default_rng(75_000 + seed)",
    "path_A_boot_stability": "default_rng(76_000 + seed)  # re-seeded per R",
    "path_B_record": "default_rng(10_000 + seed)  # unchanged from run_resolution*.py",
    "path_C_record_j": "default_rng(80_000 + 1000 * seed + j)",
}


# --------------------------------------------------------------------------------------
# aggregation helpers (the only new numerics; sample_shots itself is untouched)
# --------------------------------------------------------------------------------------
def regroup(chunks: np.ndarray, R: int) -> np.ndarray:
    """Sum adjacent sub-runs of a fixed record down to R groups.  (n, 128, K) -> (n, R, K).

    Group r holds sub-runs [r * 128//R, (r+1) * 128//R), so the per-group count is a sum of
    multinomial draws and is distributed exactly like one fresh draw of `shots // R` shots.  The
    groups are a re-partition of the SAME record, not a new measurement.
    """
    n, c, k = chunks.shape
    assert c % R == 0, f"{c} sub-runs do not split into {R} groups"
    return chunks.reshape(n, R, c // R, k).sum(axis=2)


def consensus(chunks: np.ndarray) -> np.ndarray:
    """Fraction of sub-runs voting for the modal class -- identical to run_resolution.consensus."""
    votes = chunks.argmax(axis=2)
    k = chunks.shape[2]
    return np.array([np.bincount(v, minlength=k).max() / votes.shape[1] for v in votes])


def margin_of(p_hat: np.ndarray) -> np.ndarray:
    srt = np.sort(p_hat, 1)[:, ::-1]
    return srt[:, 0] - srt[:, 1]


def dist_signals(p_hat: np.ndarray) -> dict:
    """The four shot-aggregate signals, read off p_hat exactly as process_signals does."""
    srt = np.sort(p_hat, axis=1)[:, ::-1]
    ent = -np.sum(np.where(p_hat > 0, p_hat * np.log(np.maximum(p_hat, 1e-300)), 0.0), axis=1)
    var_z = (1.0 - S._expval_z(p_hat, 0) ** 2) + (1.0 - S._expval_z(p_hat, 1) ** 2)
    return {"margin": srt[:, 0] - srt[:, 1],
            "confidence": srt[:, 0],
            "neg_entropy": 1.0 - ent / math.log(p_hat.shape[1]),
            "neg_var_Z": -var_z}


def _stats(v: list, pct=(2.5, 97.5)) -> dict:
    a = np.asarray([x for x in v if np.isfinite(x)], dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    out = {"n": int(a.size), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
           "range": float(a.max() - a.min())}
    out["sd"] = float(a.std(ddof=1)) if a.size > 1 else 0.0
    if a.size > 1:
        se = out["sd"] / math.sqrt(a.size)
        out["mean_ci95_normal"] = [out["mean"] - 1.959963985 * se, out["mean"] + 1.959963985 * se]
        out["percentile_interval"] = [float(np.percentile(a, pct[0])),
                                      float(np.percentile(a, pct[1]))]
    return out


# --------------------------------------------------------------------------------------
# path A: one record, every R read off it
# --------------------------------------------------------------------------------------
def path_A(p_exact: np.ndarray, y: np.ndarray, shots: int, seed: int, with_boot: bool) -> dict:
    rng = np.random.default_rng(70_000 + seed)
    rec = S.sample_shots(p_exact, shots, rng, n_chunks=BASE_CHUNKS)
    counts0, p0 = rec["counts"], rec["p_hat"]
    correct = p0.argmax(1) == y                      # counts@<shots>, one basis for every R
    sig0 = dist_signals(p0)

    by_R, score_err, auroc_err = {}, {s: 0.0 for s in DIST_SIGNALS}, {s: 0.0 for s in DIST_SIGNALS}
    counts_err = p_hat_err = 0.0
    boot0 = boot_err = None
    for R in R_GRID:
        ch = regroup(rec["chunks"], R)
        counts_R = ch.sum(axis=1)
        p_R = counts_R / shots
        counts_err = max(counts_err, float(np.abs(counts_R - counts0).max()))
        p_hat_err = max(p_hat_err, float(np.abs(p_R - p0).max()))
        sig_R = dist_signals(p_R)
        c = consensus(ch)
        entry = {"subruns_per_group": BASE_CHUNKS // R, "shots_per_group": shots // R,
                 "consensus_auroc": S.auroc(c, correct),
                 "consensus_n_distinct_values": int(len(np.unique(c))),
                 "consensus_fraction_at_max": float(np.mean(c == c.max()))}
        for s in DIST_SIGNALS:
            entry[f"{s}_auroc"] = S.auroc(sig_R[s], correct)
            score_err[s] = max(score_err[s], float(np.abs(sig_R[s] - sig0[s]).max()))
            auroc_err[s] = max(auroc_err[s], abs(entry[f"{s}_auroc"] - S.auroc(sig0[s], correct)))
        if with_boot:
            # counts are identical across R, so a re-seeded bootstrap must also be identical
            b = S.process_signals({"p_hat": p_R, "counts": counts_R, "chunks": ch, "shots": shots},
                                  np.random.default_rng(76_000 + seed))["boot_stability"]
            if boot0 is None:
                boot0, boot_err = b, 0.0
            boot_err = max(boot_err, float(np.abs(b - boot0).max()))
            entry["boot_stability_auroc"] = S.auroc(b, correct)
        by_R[str(R)] = entry

    worst = max(max(score_err.values()), max(auroc_err.values()), counts_err, p_hat_err)
    inv = {"reference": "all R compared against the single fixed record",
           "max_abs_score_err_over_R": score_err,
           "max_abs_auroc_err_over_R": auroc_err,
           "max_abs_counts_err_over_R": counts_err,
           "max_abs_p_hat_err_over_R": p_hat_err,
           "worst_abs_err": worst,
           "criterion": "max absolute error == 0 (exact float equality)",
           "pass": bool(worst == 0.0)}
    if with_boot:
        inv["max_abs_boot_stability_err_over_R"] = boot_err
        inv["pass"] = bool(inv["pass"] and boot_err == 0.0)
    cons = [by_R[str(R)]["consensus_auroc"] for R in R_GRID]
    return {"correct_basis": f"counts@{shots}",
            "correct_basis_note": "the one fixed record; identical for every R by construction",
            "n": int(len(y)), "n_correct": int(correct.sum()),
            "base_n_chunks": BASE_CHUNKS, "shots_per_base_subrun": shots // BASE_CHUNKS,
            "by_R": by_R,
            "invariance_check": inv,
            "consensus_auroc_range_over_R": float(np.nanmax(cons) - np.nanmin(cons)),
            "footnote": ("summing 128//R adjacent 8-shot sub-runs is distributed exactly like one "
                         "fresh draw of shots//R shots (sum of multinomials): path A measures the "
                         "same statistic on a different realisation that shares the base record"),
            "record": rec}


# --------------------------------------------------------------------------------------
# path A': permute the sub-run bundles, keep the record
# --------------------------------------------------------------------------------------
def path_A_prime(rec: dict, correct: np.ndarray, seed: int, n_perm: int,
                 identity_auroc: dict) -> dict:
    rng = np.random.default_rng(75_000 + seed)
    per_R = {str(R): [] for R in R_GRID}
    for _ in range(n_perm):
        perm = rng.permutation(BASE_CHUNKS)          # one bundle order, shared by all instances
        ch_p = rec["chunks"][:, perm, :]
        for R in R_GRID:
            per_R[str(R)].append(S.auroc(consensus(regroup(ch_p, R)), correct))
    by_R, structural_ok = {}, True
    for R in R_GRID:
        st = _stats(per_R[str(R)])
        st["identity_order_auroc"] = identity_auroc[str(R)]
        st["structural_zero_expected"] = bool(R == BASE_CHUNKS)
        st["max_abs_dev_from_identity"] = float(
            max(abs(v - identity_auroc[str(R)]) for v in per_R[str(R)]))
        # the exact test is "every permutation gives the same number"; the ddof=1 sd of a constant
        # float64 sequence can still come back as a ~1e-16 residual of the two-pass variance
        # formula, so the sd is reported but is not what the structural claim is judged on
        st["auroc_exactly_constant_over_permutations"] = bool(
            st["range"] == 0.0 and st["max_abs_dev_from_identity"] == 0.0)
        st["sd_float_residual"] = bool(st["sd"] != 0.0
                                       and st["auroc_exactly_constant_over_permutations"])
        if R == BASE_CHUNKS:
            structural_ok = st["auroc_exactly_constant_over_permutations"]
        by_R[str(R)] = st
    return {"correct_basis": "counts@1024",
            "correct_basis_note": "same fixed record as path A; permutation changes no count",
            "n_perm": n_perm, "unit_of_permutation": "8-shot sub-run bundle (never single shots)",
            "scope_limit_1": ("this is sensitivity to how the 128 bundles are gathered, not "
                              "shot-level assignment sensitivity: bundle contents stay fixed"),
            "scope_limit_2": ("at R = 128 the sub-runs map 1:1 to groups and the majority vote is "
                              "order-invariant, so that row is a structural zero, not evidence"),
            "by_R": by_R,
            "R128_structural_zero_check_pass": structural_ok}


# --------------------------------------------------------------------------------------
# path B: the existing behaviour, re-measured
# --------------------------------------------------------------------------------------
def path_B(p_eval: np.ndarray, y_eval: np.ndarray, p_second: np.ndarray | None,
           shots: int, seed: int, draw_second_first: bool) -> dict:
    """R-specific records, stream re-seeded per R -- verbatim the existing convention.

    `draw_second_first` reproduces `run_resolution_devselect.py`, which draws the validation record
    first and the dev record second from the same stream; when the evaluated split IS validation we
    pass p_second=None and draw only it, matching `run_resolution.py` bit for bit.
    """
    by_R = {}
    for R in R_GRID:
        if shots % R:
            continue
        rng = np.random.default_rng(10_000 + seed)
        if draw_second_first:
            _ = S.sample_shots(p_second, shots, rng, n_chunks=R)   # val drawn first, discarded
        rec = S.sample_shots(p_eval, shots, rng, n_chunks=R)
        corr = rec["p_hat"].argmax(1) == y_eval                    # basis moves with R
        by_R[str(R)] = {"shots_per_subrun": shots // R,
                        "n_correct": int(corr.sum()),
                        "consensus_auroc": S.auroc(consensus(rec["chunks"]), corr),
                        "margin_auroc": S.auroc(margin_of(rec["p_hat"]), corr),
                        "confidence_auroc": S.auroc(dist_signals(rec["p_hat"])["confidence"], corr)}
    marg = [by_R[k]["margin_auroc"] for k in by_R]
    cons = [by_R[k]["consensus_auroc"] for k in by_R]
    return {"correct_basis": f"counts@{shots}",
            "correct_basis_note": ("the R-specific regenerated record, so the basis itself changes "
                                   "with R; same rule as path C is applied per record"),
            "by_R": by_R,
            "margin_auroc_range_over_R": float(np.nanmax(marg) - np.nanmin(marg)),
            "consensus_auroc_range_over_R": float(np.nanmax(cons) - np.nanmin(cons)),
            "interpretation": ("a difference observed in one run in which R and the shot record "
                               "changed together; not an estimate of variation and not "
                               "attributable to either component")}


# --------------------------------------------------------------------------------------
# path C: M independent records, every R inside each record
# --------------------------------------------------------------------------------------
def path_C(p_exact: np.ndarray, y: np.ndarray, shots: int, seed: int, m_records: int) -> dict:
    pex_correct = p_exact.argmax(1) == y
    per_record, rows_counts, rows_pexact, marg_counts, marg_pexact = [], [], [], [], []
    spread = {"counts": 0.0, "p_exact": 0.0}
    for j in range(m_records):
        rng = np.random.default_rng(80_000 + 1000 * seed + j)
        rec = S.sample_shots(p_exact, shots, rng, n_chunks=BASE_CHUNKS)
        corr_j = rec["counts"].argmax(1) == y                      # counts@rep<j>
        mg = margin_of(rec["p_hat"])
        a_counts = {str(R): S.auroc(consensus(regroup(rec["chunks"], R)), corr_j) for R in R_GRID}
        a_pexact = {str(R): S.auroc(consensus(regroup(rec["chunks"], R)), pex_correct)
                    for R in R_GRID}
        mc, mp = S.auroc(mg, corr_j), S.auroc(mg, pex_correct)
        # the margin is read off counts, which do not depend on R: verify, do not assume
        for R in R_GRID:
            m_R = dist_signals(regroup(rec["chunks"], R).sum(axis=1) / shots)["margin"]
            spread["counts"] = max(spread["counts"], abs(S.auroc(m_R, corr_j) - mc))
            spread["p_exact"] = max(spread["p_exact"], abs(S.auroc(m_R, pex_correct) - mp))
        rows_counts.append(a_counts)
        rows_pexact.append(a_pexact)
        marg_counts.append(mc)
        marg_pexact.append(mp)
        per_record.append({"j": j, "rng": f"default_rng({80_000 + 1000 * seed + j})",
                           "correct_basis": f"counts@rep{j}", "n_correct": int(corr_j.sum()),
                           "margin_auroc": mc, "consensus_auroc_by_R": a_counts})

    def _block(rows, margins, basis, note, within_R_spread):
        by_R = {str(R): {"consensus_auroc_across_records": _stats([r[str(R)] for r in rows])}
                for R in R_GRID}
        pairs = {}
        for R1, R2 in itertools.combinations(R_GRID, 2):
            d = [r[str(R1)] - r[str(R2)] for r in rows]
            pairs[f"R{R1}_minus_R{R2}"] = _stats(d)
        rec_sd = [by_R[str(R)]["consensus_auroc_across_records"]["sd"] for R in R_GRID]
        paired_abs = [abs(v["mean"]) for v in pairs.values() if v["mean"] is not None]
        max_sd, max_pd = float(np.max(rec_sd)), float(np.max(paired_abs))
        if max_pd > max_sd:
            verdict = ("in this range the paired R effect exceeds the record-realisation sd "
                       f"(max |paired mean| {max_pd:.4f} > max across-record sd {max_sd:.4f})")
        else:
            verdict = ("the record-realisation sd is at least as large as every paired R effect "
                       f"(max across-record sd {max_sd:.4f} >= max |paired mean| {max_pd:.4f}), so "
                       "row-to-row differences in the resolution table cannot be read as an R "
                       "effect")
        return {"correct_basis": basis, "correct_basis_note": note,
                "consensus_by_R": by_R,
                "consensus_paired_R_differences_within_record": pairs,
                "margin_auroc_across_records": _stats(margins),
                "margin_auroc_within_record_max_abs_R_spread": within_R_spread,
                "separation": {"R_effect_max_abs_paired_mean": max_pd,
                               "record_realisation_sd_max_over_R": max_sd,
                               "record_realisation_sd_mean_over_R": float(np.mean(rec_sd)),
                               "margin_record_realisation_sd": _stats(margins).get("sd"),
                               "verdict": verdict}}

    return {"M": m_records, "rng_stream": STREAMS["path_C_record_j"],
            "basis_counts_rep": _block(
                rows_counts, marg_counts, "counts@rep<j>",
                "record j's own shot aggregate (section 6 rule)", spread["counts"]),
            "basis_p_exact": _block(
                rows_pexact, marg_pexact, "p_exact",
                "fixed infinite-shot argmax; reported separately, never mixed with the other basis",
                spread["p_exact"]),
            "per_record": per_record}


# --------------------------------------------------------------------------------------
# derived report: which R pairs clear the record-realisation variation, pair by pair
# --------------------------------------------------------------------------------------
def classify_pairs(src: Path) -> dict:
    """Read a finished results file and compare EACH R pair's effect to the record sd.

    `separation.verdict` inside the results file is about the largest pair only.  Reading it as a
    statement about every row of the resolution table would be wrong: the design (section 6) asks
    for the two quantities side by side precisely so that row-to-row differences are not read as an
    R effect when they sit under the record-realisation variation.  This derives that per pair and
    writes its own file; it recomputes nothing and modifies no stored number.
    """
    d = json.loads(src.read_text(encoding="utf-8"))
    out = {"experiment": "p1_e3_pair_classification",
           "derived_from": src.name,
           "derived_from_scripts_sha256": d["provenance"]["scripts_sha256"],
           "provenance_now": S.provenance(),
           "provenance_note": ("`classify_pairs` was added to this script after the experiment run "
                               "that produced derived_from, so scripts_sha256 differs between the "
                               "two provenance blocks.  The addition is read-only post-processing "
                               "and changes no experiment number; re-running the experiment with "
                               "the current script reproduces the same results under a new hash."),
           "design_source": d["design_source"],
           "rule": ("a pair's effect counts as separable only when |seed-mean paired difference| "
                    "exceeds the record-realisation sd of both R values in the pair (the stricter "
                    "of the two); otherwise the difference between those two rows cannot be read "
                    "as an R effect"),
           "recomputes_nothing": True,
           "splits": {}}
    for sp in ("dev", "val"):
        rsd = d["summary"][sp]["record_realisation_sd"]["consensus_by_R_mean_over_seeds"]
        runs = d["runs"]
        pairs, exceeds, below = {}, [], []
        keys = list(runs[0][sp]["path_C_repeat_records"]["basis_counts_rep"]
                    ["consensus_paired_R_differences_within_record"].keys())
        for k in keys:
            vals = [r[sp]["path_C_repeat_records"]["basis_counts_rep"]
                    ["consensus_paired_R_differences_within_record"][k] for r in runs]
            mean = float(np.mean([v["mean"] for v in vals]))
            R1, R2 = k.replace("R", "").split("_minus_")
            ref = float(max(rsd[R1], rsd[R2]))
            ok = bool(abs(mean) > ref)
            pairs[k] = {"seed_mean_paired_difference": mean,
                        "within_seed_paired_sd_mean_over_seeds":
                            float(np.mean([v["sd"] for v in vals])),
                        "record_realisation_sd_reference": ref,
                        "exceeds_record_realisation_sd": ok}
            (exceeds if ok else below).append(k)
        out["splits"][sp] = {
            "consensus_pairs": pairs,
            "pairs_exceeding_record_sd": exceeds,
            "pairs_below_record_sd": below,
            "reading": ("the pairs listed under pairs_below_record_sd must not be described as an "
                        "R effect: their paired difference is smaller than the variation seen "
                        "across independent shot records at the same R"),
            "margin": {
                "R_effect": 0.0,
                "R_effect_note": "exactly zero by path A (the margin is read off R-invariant counts)",
                "record_realisation_sd": d["summary"][sp]["record_realisation_sd"]
                                          ["margin_mean_over_seeds"],
                "path_B_seed_pooled_range_over_R": d["summary"][sp]["path_B_range_over_R"]
                                                    ["seed_pooled_margin_range"],
                "reading": ("the margin has no R effect at all, so the path-B spread over R is "
                            "attributable to the record realisation and the seed pooling, not to "
                            "the sub-run count")}}
    return out


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--m-records", type=int, default=20, help="path C repeats (pre-registered 20)")
    ap.add_argument("--n-perm", type=int, default=20, help="path A' permutations (design: 20)")
    ap.add_argument("--no-boot", action="store_true", help="skip the boot_stability invariance leg")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--classify-from", type=str, default="",
                    help="derive results/p1_e3_pair_classification.json from a finished results "
                         "file and exit; runs no experiment and changes no stored number")
    a = ap.parse_args()
    if a.classify_from:
        src = Path(a.classify_from)
        if not src.is_absolute():
            src = S.RESULTS / src.name
        print("wrote", S.dump(classify_pairs(src),
                              S.RESULTS / "p1_e3_pair_classification.json"))
        return
    assert a.shots % BASE_CHUNKS == 0, "shots must be divisible by 128"
    for R in R_GRID:
        assert BASE_CHUNKS % R == 0, f"R={R} does not divide {BASE_CHUNKS}"

    stored_B = {}
    for name, key in (("resolution_control.json", "val"),):
        p = S.RESULTS / name
        if p.exists():
            stored_B[key] = {r["seed"]: r for r in
                             json.loads(p.read_text(encoding="utf-8"))["runs"]}
    stored_dev = {}
    p = S.RESULTS / "resolution_devselect.json"
    if p.exists():
        stored_dev = {r["seed"]: r for r in json.loads(p.read_text(encoding="utf-8"))["runs"]}

    runs, inv_fail, struct_fail, repro = [], [], [], []
    for seed in a.seeds:
        t0 = time.time()
        split = S.build_split(seed)
        w, tr = S.train_vqc(split, seed, n_layers=a.layers, steps=a.steps)
        p_dev = S.vqc_exact_probs(split.x_dev, w, a.layers, a.depol)
        p_val = S.vqc_exact_probs(split.x_val, w, a.layers, a.depol)
        row = {"seed": seed, "selected_dev_acc": tr["selected_dev_acc"]}

        for name, p_ex, y in (("dev", p_dev, split.y_dev), ("val", p_val, split.y_val)):
            A = path_A(p_ex, y, a.shots, seed, with_boot=not a.no_boot)
            rec = A.pop("record")
            corr_fixed = rec["p_hat"].argmax(1) == y
            ident = {str(R): A["by_R"][str(R)]["consensus_auroc"] for R in R_GRID}
            Ap = path_A_prime(rec, corr_fixed, seed, a.n_perm, ident)
            B = path_B(p_ex, y, p_val if name == "dev" else None, a.shots, seed,
                       draw_second_first=(name == "dev"))
            C = path_C(p_ex, y, a.shots, seed, a.m_records)

            if not A["invariance_check"]["pass"]:
                inv_fail.append(f"seed{seed}/{name}")
            if not Ap["R128_structural_zero_check_pass"]:
                struct_fail.append(f"seed{seed}/{name}")

            # reproduction of the existing path-B numbers
            errs = []
            if name == "val" and seed in stored_B.get("val", {}):
                st = stored_B["val"][seed]["repeat_consensus"]
                for R in R_GRID:
                    if str(R) in st and str(R) in B["by_R"]:
                        errs += [abs(B["by_R"][str(R)]["consensus_auroc"] - st[str(R)]["auroc"]),
                                 abs(B["by_R"][str(R)]["margin_auroc"]
                                     - st[str(R)]["margin_auroc_same_record"])]
            if name == "dev" and seed in stored_dev:
                st = stored_dev[seed]["by_R"]
                for R in R_GRID:
                    if str(R) in st and str(R) in B["by_R"]:
                        errs += [abs(B["by_R"][str(R)]["consensus_auroc"]
                                     - st[str(R)]["dev_consensus_auroc"]),
                                 abs(B["by_R"][str(R)]["margin_auroc"]
                                     - st[str(R)]["dev_margin_auroc"])]
            if errs:
                B["reproduction_abs_err_vs_stored"] = float(max(errs))
                B["reproduction_reference"] = ("resolution_control.json" if name == "val"
                                               else "resolution_devselect.json")
                repro.append(max(errs))

            row[name] = {"path_A_fixed_record": A, "path_A_prime_assignment": Ap,
                         "path_B_regenerated": B, "path_C_repeat_records": C}

        # R selection on dev only (per-seed argmax, ties broken toward the smaller R)
        dev_A = row["dev"]["path_A_fixed_record"]["by_R"]
        dev_C = row["dev"]["path_C_repeat_records"]["basis_counts_rep"]["consensus_by_R"]
        best_A = max(R_GRID, key=lambda R: (dev_A[str(R)]["consensus_auroc"], -R))
        best_C = max(R_GRID, key=lambda R: (dev_C[str(R)]["consensus_auroc_across_records"]["mean"],
                                            -R))
        row["R_star_dev"] = {
            "selection_split": "dev", "tie_break": "smaller R",
            "pooled_selection_used": False,
            "pooled_note": "pooled selection is reserved for the external-test option (plan 3)",
            "path_A": best_A, "path_A_on_grid_boundary": best_A in (R_GRID[0], R_GRID[-1]),
            "path_C_mean_over_records": best_C,
            "path_B": max(R_GRID, key=lambda R: (
                row["dev"]["path_B_regenerated"]["by_R"][str(R)]["consensus_auroc"], -R)),
            "val_consensus_auroc_at_path_A_R_star":
                row["val"]["path_A_fixed_record"]["by_R"][str(best_A)]["consensus_auroc"],
            "val_margin_auroc_at_path_A_R_star":
                row["val"]["path_A_fixed_record"]["by_R"][str(best_A)]["margin_auroc"]}
        row["wall_seconds"] = round(time.time() - t0, 1)
        runs.append(row)
        iv = row["val"]["path_A_fixed_record"]["invariance_check"]
        cs = row["val"]["path_C_repeat_records"]["basis_counts_rep"]["separation"]
        print(f"[seed {seed}] path A invariance worst_err={iv['worst_abs_err']:.1e} "
              f"pass={iv['pass']} | path C (val) R effect {cs['R_effect_max_abs_paired_mean']:.4f} "
              f"vs record sd {cs['record_realisation_sd_max_over_R']:.4f} | "
              f"path B margin range {row['val']['path_B_regenerated']['margin_auroc_range_over_R']:.4f}"
              f" ({row['wall_seconds']}s)", flush=True)

    # ------------------------------------------------------------------ summary scalars
    def across_seeds(fn):
        return _stats([fn(r) for r in runs])

    summary = {}
    for sp in ("dev", "val"):
        pooled_B = {str(R): float(np.mean([r[sp]["path_B_regenerated"]["by_R"][str(R)]
                                           ["margin_auroc"] for r in runs])) for R in R_GRID}
        pooled_B_cons = {str(R): float(np.mean([r[sp]["path_B_regenerated"]["by_R"][str(R)]
                                                ["consensus_auroc"] for r in runs]))
                         for R in R_GRID}
        summary[sp] = {
            "record_realisation_sd": {
                "definition": ("path C: across-record sd of the AUROC at fixed R (M records, "
                               "basis counts@rep<j>).  This is the estimate of variation."),
                "consensus_by_R_mean_over_seeds": {
                    str(R): float(np.mean([r[sp]["path_C_repeat_records"]["basis_counts_rep"]
                                           ["consensus_by_R"][str(R)]
                                           ["consensus_auroc_across_records"]["sd"] for r in runs]))
                    for R in R_GRID},
                "margin_mean_over_seeds": float(np.mean(
                    [r[sp]["path_C_repeat_records"]["basis_counts_rep"]
                     ["margin_auroc_across_records"]["sd"] for r in runs])),
                "max_over_R_per_seed": across_seeds(
                    lambda r: r[sp]["path_C_repeat_records"]["basis_counts_rep"]["separation"]
                    ["record_realisation_sd_max_over_R"])},
            "R_effect_within_record": {
                "definition": ("path C: mean of the paired AUROC difference between two R values "
                               "computed inside the same record; max over the 15 pairs"),
                "max_abs_paired_mean_per_seed": across_seeds(
                    lambda r: r[sp]["path_C_repeat_records"]["basis_counts_rep"]["separation"]
                    ["R_effect_max_abs_paired_mean"]),
                "path_A_consensus_range_over_R_per_seed": across_seeds(
                    lambda r: r[sp]["path_A_fixed_record"]["consensus_auroc_range_over_R"])},
            "assignment_sd": {
                "definition": "path A': sd of the consensus AUROC over bundle-order permutations",
                "consensus_by_R_mean_over_seeds": {
                    str(R): float(np.mean([r[sp]["path_A_prime_assignment"]["by_R"][str(R)]["sd"]
                                           for r in runs])) for R in R_GRID},
                "R128_rows_exactly_constant": all(
                    r[sp]["path_A_prime_assignment"]["by_R"][str(BASE_CHUNKS)]
                    ["auroc_exactly_constant_over_permutations"] for r in runs),
                "R128_max_sd_float_residual": float(max(
                    r[sp]["path_A_prime_assignment"]["by_R"][str(BASE_CHUNKS)]["sd"]
                    for r in runs))},
            "path_B_range_over_R": {
                "definition": ("max - min over R of the path-B AUROC.  NOT an estimate of "
                               "variation: R and the shot record change together and the six "
                               "points are not repeats.  Report as a difference observed in one "
                               "run."),
                "margin_per_seed": across_seeds(
                    lambda r: r[sp]["path_B_regenerated"]["margin_auroc_range_over_R"]),
                "consensus_per_seed": across_seeds(
                    lambda r: r[sp]["path_B_regenerated"]["consensus_auroc_range_over_R"]),
                "seed_pooled_margin_auroc_by_R": pooled_B,
                "seed_pooled_margin_range": float(max(pooled_B.values()) - min(pooled_B.values())),
                "seed_pooled_consensus_auroc_by_R": pooled_B_cons,
                "seed_pooled_consensus_range": float(max(pooled_B_cons.values())
                                                     - min(pooled_B_cons.values()))},
            "path_A_margin_auroc_by_R_is_constant": {
                str(R): float(np.mean([r[sp]["path_A_fixed_record"]["by_R"][str(R)]["margin_auroc"]
                                       for r in runs])) for R in R_GRID}}

    out = {
        "experiment": "p1_e3_shot_record_paths",
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 6 (E3)",
        "reviewer_item": "M3 / P1-3",
        "provenance": S.provenance(),
        "config": {"seeds": a.seeds, "n_layers": a.layers, "shots": a.shots,
                   "depolarizing": a.depol, "steps": a.steps, "R_grid": list(R_GRID),
                   "base_n_chunks": BASE_CHUNKS, "shots_per_base_subrun": a.shots // BASE_CHUNKS,
                   "M_records_path_C": a.m_records, "n_perm_path_A_prime": a.n_perm,
                   "boot_invariance_leg": not a.no_boot,
                   "sample_shots_modified": False,
                   "rng_streams": STREAMS,
                   "correct_basis_by_path": {
                       "path_A": f"counts@{a.shots}", "path_A_prime": f"counts@{a.shots}",
                       "path_B": f"counts@{a.shots} of the R-specific regenerated record",
                       "path_C": "counts@rep<j> (primary) and p_exact (separate block)"}},
        "acceptance": {
            "path_A_margin_invariance": {
                "criterion": "max absolute error 0 across R for margin / confidence / neg_entropy "
                             "/ neg_var_Z (and boot_stability when the leg runs)",
                "failures": inv_fail, "pass": not inv_fail},
            "path_A_prime_R128_structural_zero": {
                "criterion": ("at R = 128 every permutation must give the identical AUROC: "
                              "max - min over permutations == 0 AND max deviation from the "
                              "identity order == 0"),
                "criterion_revision": (
                    "the first run of this script judged the R = 128 row on 'sd == 0' and reported "
                    "FAIL for 8 of the 10 (seed, split) blocks with sd = 1.1e-16 while the max "
                    "deviation from the identity order was exactly 0 and max - min was exactly 0 "
                    "everywhere -- i.e. the consensus AUROC was bit-identical under every "
                    "permutation and only the ddof=1 sd of a constant float64 sequence carried a "
                    "two-pass-variance residual.  The criterion was mis-specified, not the "
                    "aggregation; it is now the exact equality test and the sd is still reported "
                    "with a `sd_float_residual` flag.  The first run is kept verbatim at "
                    "results/p1_e3_shot_record_v1_sd_criterion.json."),
                "failures": struct_fail, "pass": not struct_fail},
            "path_B_reproduction_vs_stored": {
                "max_abs_err": (float(max(repro)) if repro else None),
                "n_compared": len(repro)}},
        "summary": summary,
        "narrative": {
            "path_B_wording": ("The path-B spread over R (seed-pooled margin AUROC 0.792 at R=8 to "
                               "0.822 at R=32, range 0.031 in results/resolution_control.json) is "
                               "a difference observed in one run in which the sub-run count and "
                               "the shot record changed together.  It is not pure measurement "
                               "variation and not an estimate of variation of any kind, because "
                               "the six points are neither independent repeats nor a controlled "
                               "comparison; no part of it can be attributed to R or to the record "
                               "realisation separately."),
            "estimate_of_variation": ("The record-realisation variation is estimated by path C: "
                                      "the across-record sd of the AUROC at fixed R over M "
                                      "independent records drawn from one fixed model and one "
                                      "fixed p_exact.  The assignment variation is estimated by "
                                      "path A' (bundle-order permutations on a fixed record)."),
            "path_A_role": ("Path A holds the record fixed, so the four shot-aggregate signals are "
                            "exactly constant across R and any movement of repeat_consensus is "
                            "the R effect alone.  Exact constancy is the M3 invariance check."),
            "failure_rule": ("If path A does not give exactly constant margin AUROC, that is an "
                             "implementation error: the cause is found and fixed and both the "
                             "before and the after are recorded.  The aggregation is never changed "
                             "to make a number come out."),
        },
        "runs": runs,
    }
    name = f"p1_e3_shot_record{'_' + a.tag if a.tag else ''}.json"
    print("wrote", S.dump(out, S.RESULTS / name))

    print(f"\npath A invariance: {'PASS' if not inv_fail else 'FAIL ' + str(inv_fail)}")
    print(f"path A' R=128 structural zero: {'PASS' if not struct_fail else 'FAIL'}")
    if repro:
        print(f"path B reproduction vs stored files: max abs err {max(repro):.3e}")
    for sp in ("dev", "val"):
        s = summary[sp]
        print(f"[{sp}] record-realisation sd (path C, consensus, mean over seeds, per R): "
              + ", ".join(f"R{R}={s['record_realisation_sd']['consensus_by_R_mean_over_seeds'][str(R)]:.4f}"
                          for R in R_GRID))
        print(f"[{sp}] record-realisation sd (path C, margin) = "
              f"{s['record_realisation_sd']['margin_mean_over_seeds']:.4f}")
        print(f"[{sp}] R effect (path C, max |paired mean|, mean over seeds) = "
              f"{s['R_effect_within_record']['max_abs_paired_mean_per_seed']['mean']:.4f}")
        print(f"[{sp}] assignment sd (path A', mean over seeds, per R): "
              + ", ".join(f"R{R}={s['assignment_sd']['consensus_by_R_mean_over_seeds'][str(R)]:.4f}"
                          for R in R_GRID))
        print(f"[{sp}] path B seed-pooled margin range over R = "
              f"{s['path_B_range_over_R']['seed_pooled_margin_range']:.4f} "
              "(one-run difference, not an estimate of variation)")


if __name__ == "__main__":
    main()
