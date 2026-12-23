"""E2: paired margin-vs-confidence comparison and abstention-centred metrics.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 5 (E2), with the statistical conventions of
section 2.3.  Addresses review item M4 / P1-2 and the review's section 8 wording ("best / cheapest /
not worse") and Table VI caption.

Why this script exists
----------------------
`aggregate.py:97-148` already runs paired sign tests, but **margin vs confidence is missing from
that list** -- what is in it are the post-hoc arms (`repeat_consensus`, `aux_*`, `meta_vqc`,
`best_posthoc`).  So M4's point is not "the statistics are loose" but "the comparison was never
made".  This script makes it, from E0's instance dumps, with no quantum re-execution and no
re-training: it is pure re-analysis.

What it reports
---------------
* Table 5 -- every obtained signal's AUROC, the paired difference against `margin`, the 95%
  interval with its inference-target wording, the cost axis, and the pre-specification status
  (confirmatory 1 / auxiliary / exploratory).
* Table 6 -- selective risk at the frozen operating points (0.3, 0.5, c*_dev) with target AND
  achieved coverage side by side.
* Table 7 -- AURC and E-AURC in both variants (literature-standard and operation-faithful).

Scope of the confirmatory judgement (audit point 3)
---------------------------------------------------
Exactly one confirmatory comparison is made: the paired AUROC difference
`delta = AUROC(margin) - AUROC(confidence)` in the primary setting (noiseless, n_layers = 3,
1024 shots) on the primary evaluation split.  Everything else -- the two other settings, the other
11-12 signals, selective risk, AURC, E-AURC, risk differences -- is auxiliary or exploratory and is
visually separated in the tables.  Every interval resamples instances only while the trained models
stay fixed, so every interval is sampling uncertainty **conditional on the trained models**; no
re-training variation is propagated.  No equivalence or non-inferiority test is performed anywhere
(v02 section 2.3 removed it).

Usage (qja env):
  python scripts/20_analysis/p1_e2_paired_signals.py --selfcheck
  python scripts/20_analysis/p1_e2_paired_signals.py --primary-tag p1_main_L3_s1024_noiseless \
      --aux-tag p1_noise_L3_s1024_d001 --aux-tag p1_lowshot_L3_s128
  python scripts/20_analysis/p1_e2_paired_signals.py          # auto-discovers whatever E0 dumped

E1's external-test dumps carry their own tag (`e1_*`), so the confirmatory judgement only lands on
the test split when that tag is named as the primary one:
  python scripts/20_analysis/p1_e2_paired_signals.py --primary-tag e1_<tag> --primary-split test \
      --aux-tag p1_main_L3_s1024_noiseless --splits test val
Without that, the judgement falls back to `val` and says so in `inference_scope.confirmatory_split`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_experiments"))
import sqa_core as S            # noqa: E402
import p1_core_ext as X         # noqa: E402
import run_core as RC           # noqa: E402  (read-only: the signal provenance categories)
import p1_e2_stats as E2        # noqa: E402

PRIMARY_SIGNAL = "margin"
REFERENCE_SIGNAL = "confidence"
PRIMARY_SETTING_MARKERS = ("L3", "s1024", "noiseless")
INSTANCE_FILE_RE = re.compile(r"^(?P<tag>.+?)_seed(?P<seed>\d+)_(?P<split>[a-z]+)$")

# v02 section 5 procedure 4: the cost axis.  E3 produces the measured per-signal cost table; until
# that exists the cost column carries the structural facts only, with the source named.
COST_AXIS_SOURCE = "pending E3 (v02 section 6); the structural facts below are not measured timings"
COST_CLASS = {
    "judgment_process": "same shot record as the gate itself; no extra circuit execution",
    "post_hoc_meta": "derived from the same shot record (sub-run chunks); no extra circuit "
                     "execution, additional post-processing only",
    "post_hoc_learned": "extra fitted model on top of the same shot record; training cost on dev",
    "feature_only": "computed from the classical feature vectors; no circuit execution and no "
                    "shot record at all",
    "external_model": "a separate language-model forward pass per instance; by far the largest "
                      "per-instance cost of the thirteen and the only one that leaves the local "
                      "pipeline",
}
# `run_core.CATEGORY` covers the ten signals that run_core produces; the feature-only arms and the
# LM arm come from other scripts, so their cost class is named here instead of falling through to a
# default that would understate the LM arm's cost
EXTRA_COST_CATEGORY = {"ood_centroid_min_dist": "feature_only", "ood_knn_mean_dist": "feature_only",
                       "llm_review": "external_model"}


def cost_class(name: str) -> str:
    cat = RC.CATEGORY.get(name) or EXTRA_COST_CATEGORY.get(name)
    return COST_CLASS.get(cat, f"cost class not registered for signal {name!r}")


SAME_COST_PAIR_NOTE = (
    "margin and confidence are both read off the SAME shot record and cost the same, so 'cheaper' "
    "is not a point of difference between them; the manuscript's 'cheapest' wording does not hold "
    "against confidence (v02 section 5 procedure 4)")


# --------------------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------------------
def discover_dumps(instances_dir=X.INSTANCES_DIR) -> dict:
    """Map tag -> seed -> split -> path over `results/instances/*.npz`.

    When a tag has an `_llm13` companion (the 13-signal merge of `p1_dump_llm.py`), that file wins
    for the same base tag and seed, so the comparison runs over the widest signal set E0 obtained.
    """
    found: dict = {}
    for p in sorted(Path(instances_dir).glob("*.npz")):
        m = INSTANCE_FILE_RE.match(p.stem)
        if not m:
            continue
        tag, seed, split = m["tag"], int(m["seed"]), m["split"]
        base = tag[:-len("_llm13")] if tag.endswith("_llm13") else tag
        slot = found.setdefault(base, {}).setdefault(seed, {})
        prev = slot.get(split)
        if prev is None or (tag.endswith("_llm13") and not prev["tag"].endswith("_llm13")):
            slot[split] = {"path": p, "tag": tag}
    return found


def pick_primary_tag(found: dict, requested: str | None) -> str | None:
    if requested:
        return requested if requested in found else None
    cands = [t for t in found if all(k in t for k in PRIMARY_SETTING_MARKERS)]
    if not cands:
        return None
    # the production tags are preferred over a smoke tag of the same setting
    prod = [t for t in cands if "smoke" not in t]
    pool = prod or cands
    return sorted(pool, key=lambda t: (-max(found[t]), t))[0]


def load_pair(entry: dict, eval_split: str, dev_entry: dict | None = None) -> dict | None:
    """Load one evaluation split for a single seed, plus the dev scores that set the thresholds.

    E1's external-test dumps (`p1_e1_main_seed<k>_test.npz`) are evaluation-only: they carry the
    dev-frozen `op_point_thresholds` but no dev companion file, because the dev split belongs to the
    E0 dump of the same seed and setting.  `dev_entry` supplies that companion, which is legitimate
    only because it is the SAME seed, the SAME trained model and the SAME preprocessing state -- the
    signal scales therefore match.  When no dev source is available the operating points fall back
    to the thresholds stored in the dump and the operation-faithful AURC variant is skipped, both of
    which are recorded rather than silently substituted.
    """
    if eval_split not in entry:
        return None
    src = dev_entry if (dev_entry and "dev" in dev_entry) else entry
    dev = X.load_instances(src["dev"]["path"]) if "dev" in src else None
    ev = X.load_instances(entry[eval_split]["path"])
    en = [str(s) for s in ev["signal_names"]]
    dn = [str(s) for s in dev["signal_names"]] if dev is not None else en
    names = [n for n in X.SIGNAL_ORDER if n in dn and n in en]
    names += sorted(set(en) & set(dn) - set(X.SIGNAL_ORDER))
    stored_thr = (ev["op_point_thresholds"] if "op_point_thresholds" in ev else None)
    return {
        "dev": dev, "eval": ev, "names": names,
        "dev_scores": ({n: dev["signal_scores"][:, dn.index(n)] for n in names}
                       if dev is not None else None),
        "dev_source": (X.rel(src["dev"]["path"]) if dev is not None else None),
        "dev_is_foreign_tag": bool(dev is not None and src is not entry),
        "eval_scores": {n: ev["signal_scores"][:, en.index(n)] for n in names},
        "stored_op_thresholds": ({n: stored_thr[en.index(n)] for n in names}
                                 if stored_thr is not None else None),
        "correct": ev["correct"].astype(bool),
        "op_names": [str(s) for s in ev["op_point_names"]],
        "op_targets": [float(v) for v in ev["op_point_targets"]],
        "n_eval": int(len(ev["y_true"])),
        "n_dev": int(len(dev["y_true"])) if dev is not None else None,
        "instance_id": [str(s) for s in ev["instance_id"]],
        "correct_basis": str(ev["correct_basis"]),
        "source_name": str(ev["source_name"]),
        "files": {**({"dev": X.rel(src["dev"]["path"])} if dev is not None else {}),
                  eval_split: X.rel(entry[eval_split]["path"])},
        "signals_missing_of_13": [n for n in X.SIGNAL_ORDER if n not in names],
    }


# --------------------------------------------------------------------------------------
# per-seed analysis
# --------------------------------------------------------------------------------------
def analyse_seed(d: dict, seed: int, n_boot: int, do_delong: bool) -> dict:
    """Every paired comparison against `margin` plus the abstention metrics, for one seed."""
    c = d["correct"]
    names = d["names"]
    if PRIMARY_SIGNAL not in names:
        return {"seed": seed, "error": f"{PRIMARY_SIGNAL} is absent from this dump"}
    a = d["eval_scores"][PRIMARY_SIGNAL]
    out = {"seed": seed, "n_eval": d["n_eval"], "n_dev": d["n_dev"],
           "n_correct": int(c.sum()), "n_incorrect": int((~c).sum()),
           "correct_basis": d["correct_basis"], "source_name": d["source_name"],
           "files": d["files"], "signals_compared": names,
           "signals_missing_of_13": d["signals_missing_of_13"],
           "auroc": {n: S.auroc(d["eval_scores"][n], c) for n in names},
           "separation": {n: S.separation(d["eval_scores"][n], c) for n in names},
           "paired_vs_margin": {}, "operating_points": {}, "aurc": {}}

    for n in names:
        if n == PRIMARY_SIGNAL:
            continue
        b = d["eval_scores"][n]
        row = {
            "unstratified": E2.paired_auroc_bootstrap(
                a, b, c, np.random.default_rng(E2.BOOTSTRAP_STREAM_OFFSET + seed), n_boot=n_boot),
            "stratified": E2.paired_auroc_bootstrap(
                a, b, c, np.random.default_rng(E2.BOOTSTRAP_STREAM_OFFSET + seed), n_boot=n_boot,
                stratified=True),
            "role": ("confirmatory_candidate" if n == REFERENCE_SIGNAL else "exploratory"),
            "cost_class": cost_class(n),
        }
        if do_delong and n == REFERENCE_SIGNAL:
            row["delong_secondary"] = E2.delong_delta(a, b, c)
        row["judgement"] = E2.judge_two_axis(
            row["unstratified"]["delta"], row["unstratified"]["ci_low"],
            row["unstratified"]["ci_high"], PRIMARY_SIGNAL, n)
        out["paired_vs_margin"][n] = row

    # ---- abstention-centred metrics (auxiliary) --------------------------------------
    dvs = d["dev_scores"]
    stored = d["stored_op_thresholds"]
    out["threshold_provenance"] = {
        "dev_source": d["dev_source"], "dev_from_other_tag": d["dev_is_foreign_tag"],
        "stored_thresholds_available": stored is not None,
        "note": ("thresholds re-derived from the dev dump of the same seed and setting"
                 if dvs is not None else
                 "no dev dump for this evaluation-only file; the dev-frozen thresholds stored in "
                 "the dump are used and the operation-faithful AURC variant is not computed"),
    }
    for n in names:
        out["operating_points"][n] = E2.operating_points(
            None if dvs is None else dvs[n], d["eval_scores"][n], c,
            d["op_names"], d["op_targets"],
            stored_thresholds=None if stored is None else stored[n])
        out["aurc"][n] = E2.aurc_pair(None if dvs is None else dvs[n], d["eval_scores"][n], c)
    if REFERENCE_SIGNAL in names:
        out["risk_difference_margin_minus_confidence"] = E2.paired_risk_difference(
            None if dvs is None else dvs[PRIMARY_SIGNAL], d["eval_scores"][PRIMARY_SIGNAL],
            None if dvs is None else dvs[REFERENCE_SIGNAL], d["eval_scores"][REFERENCE_SIGNAL],
            c, d["op_names"], d["op_targets"],
            np.random.default_rng(E2.BOOTSTRAP_STREAM_OFFSET + 500 + seed), n_boot=n_boot,
            stored_a=None if stored is None else stored[PRIMARY_SIGNAL],
            stored_b=None if stored is None else stored[REFERENCE_SIGNAL])
    return out


# --------------------------------------------------------------------------------------
# seed aggregation
# --------------------------------------------------------------------------------------
def common_split_check(loaded: dict, eval_split: str) -> dict:
    """Do the seeds share one evaluation split?  `bootstrap_cluster` is only defined if they do."""
    ids = {k: v["instance_id"] for k, v in loaded.items()}
    seeds = sorted(ids)
    if len(seeds) < 2:
        return {"common": False, "n_seeds": len(seeds),
                "reason": "fewer than two seeds are available"}
    first = ids[seeds[0]]
    same = all(ids[s] == first for s in seeds)
    inter = set(first)
    union = set(first)
    for s in seeds[1:]:
        inter &= set(ids[s])
        union |= set(ids[s])
    return {
        "common": bool(same), "n_seeds": len(seeds),
        "n_common_instances": len(inter), "n_union_instances": len(union),
        "mean_split_size": float(np.mean([len(ids[s]) for s in seeds])),
        "reason": None if same else (
            f"the {len(seeds)} seeds do not share one evaluation split: the {eval_split} sets "
            f"intersect in {len(inter)} of a mean {np.mean([len(ids[s]) for s in seeds]):.0f} "
            "instances because the three-way protocol re-splits the same 719 images per seed; "
            "bootstrap_cluster as defined in v02 section 2.3 item 3 ('공통 test') is therefore not "
            "applicable here and is reported as not applicable rather than approximated"),
    }


def aggregate_signal(loaded: dict, per_seed: dict, signal: str, eval_split: str,
                     n_boot: int, cluster_ok: dict) -> dict:
    seeds = sorted(per_seed)
    deltas = [per_seed[s]["paired_vs_margin"].get(signal, {})
                           .get("unstratified", {}).get("delta") for s in seeds]
    deltas = [None if v is None else float(v) for v in deltas]
    agg = {
        "signal": signal, "n_seeds": len(seeds),
        "per_seed_delta": dict(zip(map(str, seeds), deltas)),
        "delta_over_seeds": X.agg([v for v in deltas if v is not None]),
        "auroc_margin_over_seeds": X.agg([per_seed[s]["auroc"].get(PRIMARY_SIGNAL) for s in seeds]),
        "auroc_other_over_seeds": X.agg([per_seed[s]["auroc"].get(signal) for s in seeds]),
        "sign_test_direction_cue_only": E2.seed_sign_test(deltas),
    }
    # the per-seed paired instance intervals.  When the seeds do not share one evaluation split,
    # v02 section 5 procedure 1 makes these the primary readout ("시드별로 대응 인스턴스
    # 부트스트랩") and the seed aggregation only a descriptive spread, so the direction tally is
    # reported explicitly instead of being hidden behind a single aggregated number.
    verd = []
    for s in seeds:
        u = per_seed[s]["paired_vs_margin"].get(signal, {}).get("unstratified")
        if u is None:
            continue
        verd.append(("a_higher" if u["ci_excludes_zero"] and u["delta"] > 0 else
                     "b_higher" if u["ci_excludes_zero"] else "direction_not_established"))
    agg["per_seed_judgement_summary"] = {
        "n_seeds_with_interval": len(verd),
        "n_margin_higher": verd.count("a_higher"),
        "n_other_higher": verd.count("b_higher"),
        "n_direction_not_established": verd.count("direction_not_established"),
        "per_seed_verdicts": dict(zip(map(str, seeds), verd)),
        "role": "primary readout when the seeds do not share one evaluation split",
    }
    agg["stratified_sensitivity"] = {
        str(s): {k: per_seed[s]["paired_vs_margin"].get(signal, {})
                  .get("stratified", {}).get(k)
                 for k in ("delta", "ci_low", "ci_high", "ci_excludes_zero")}
        for s in seeds}
    if cluster_ok["common"]:
        triples = [(loaded[s]["eval_scores"][PRIMARY_SIGNAL], loaded[s]["eval_scores"][signal],
                    loaded[s]["correct"]) for s in seeds
                   if signal in loaded[s]["eval_scores"]]
        agg["bootstrap_cluster"] = E2.bootstrap_cluster(
            triples, np.random.default_rng(E2.BOOTSTRAP_STREAM_OFFSET), n_boot=n_boot)
        agg["bootstrap_cluster"]["applicable"] = True
    else:
        agg["bootstrap_cluster"] = {"applicable": False, **cluster_ok,
                                    "inference_target": E2.CLUSTER_TARGET}
        agg["bootstrap_over_seeds"] = E2.bootstrap_over_seeds(
            deltas, np.random.default_rng(E2.BOOTSTRAP_STREAM_OFFSET), n_boot=n_boot)

    # which interval the judgement is read from, in a fixed order of preference, so that a
    # degenerate fallback can never masquerade as a seed-level interval
    src, how = None, None
    if agg["bootstrap_cluster"].get("applicable"):
        src, how = agg["bootstrap_cluster"], "bootstrap_cluster"
    elif agg.get("bootstrap_over_seeds", {}).get("available"):
        src, how = agg["bootstrap_over_seeds"], "bootstrap_over_seeds"
    elif len(seeds) == 1:
        s = seeds[0]
        src = dict(per_seed[s]["paired_vs_margin"][signal]["unstratified"])
        src["delta_seed_mean"] = src["delta"]
        how = "single_seed_paired_instance_bootstrap"
    agg["interval_used"] = {
        "how": how, **({} if src is None else src),
        "why": {
            "bootstrap_cluster": "the seeds share one evaluation split, so instances are resampled "
                                 "once and all seeds are recomputed on that resample",
            "bootstrap_over_seeds": "the seeds do not share one evaluation split, so the "
                                    "per-seed differences themselves are resampled; the inference "
                                    "target differs from bootstrap_cluster and is stated above",
            "single_seed_paired_instance_bootstrap": "only one seed is available, so no "
                                                     "seed-level interval exists; the paired "
                                                     "instance bootstrap of that one seed is used "
                                                     "and the judgement is conditional on that "
                                                     "single trained model",
        }.get(how, "no interval could be formed"),
    }
    agg["interval_used"]["status"] = (
        "primary" if how in ("bootstrap_cluster", "single_seed_paired_instance_bootstrap")
        else "descriptive spread; the per-seed instance intervals above are the primary readout")
    if src is not None and np.isfinite(src.get("ci_low", np.nan)):
        agg["judgement_seed_level"] = E2.judge_two_axis(
            src.get("delta_seed_mean", float("nan")), src["ci_low"], src["ci_high"],
            PRIMARY_SIGNAL, signal)
        agg["judgement_seed_level"]["interval_source"] = how
        agg["judgement_seed_level"]["interval_kind"] = src.get("kind")
        agg["judgement_seed_level"]["interval_inference_target"] = src.get("inference_target")
        agg["judgement_seed_level"]["status"] = agg["interval_used"]["status"]
    return agg


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
def _f(v, nd=4):
    if v is None:
        return "n/a"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "n/a" if not np.isfinite(f) else f"{f:.{nd}f}"


def table5(block: dict, holm_adj: dict) -> str:
    """Signal-by-signal AUROC and paired difference, confirmatory row separated from exploratory."""
    seeds = sorted(block["per_seed"])
    s0 = block["per_seed"][seeds[0]]
    lines = [
        f"Table 5. Paired comparison against `{PRIMARY_SIGNAL}` -- setting `{block['tag']}`, "
        f"split `{block['eval_split']}`, {len(seeds)} seed(s).",
        *(["", f"CAVEAT: {block['split_caveat']}."] if block.get("split_caveat") else []),
        "",
        "| signal | pre-specification | AUROC (seed mean) | paired delta vs margin (seed mean) | "
        "95% interval | interval kind | exceeds d=0.02 | Holm-adj p (instance level) | cost axis |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows_conf, rows_expl = [], []
    for name, agg in block["seed_level"].items():
        src = agg.get("interval_used", {})
        jd = agg.get("judgement_seed_level", {})
        axb = jd.get("axis_B_reference_width", {})
        role = ("CONFIRMATORY (pre-specified, 1 of 1)" if name == REFERENCE_SIGNAL
                and block["is_primary_setting"] and block["is_primary_split"]
                else "exploratory")
        cost = cost_class(name)
        row = (f"| {name} | {role} | {_f(agg['auroc_other_over_seeds']['mean'])} | "
               f"{_f(agg['delta_over_seeds']['mean'])} | "
               f"[{_f(src.get('ci_low'))}, {_f(src.get('ci_high'))}] | "
               f"{src.get('how', 'n/a')} | "
               f"{'yes' if axb.get('point_exceeds') else 'no'} | "
               f"{'excluded (pre-specified)' if name == REFERENCE_SIGNAL else _f(holm_adj.get(name))} | "
               f"{cost} |")
        (rows_conf if role.startswith("CONFIRMATORY") else rows_expl).append(row)
    lines += rows_conf
    if rows_conf and rows_expl:
        lines.append("| --- *confirmatory above / exploratory below* --- | | | | | | | | |")
    lines += rows_expl
    lines += [
        "",
        f"`margin` AUROC (seed mean): "
        f"{_f(next(iter(block['seed_level'].values()))['auroc_margin_over_seeds']['mean'])}. "
        f"n_eval = {s0['n_eval']}, n_incorrect = {s0['n_incorrect']} (seed {seeds[0]}).",
        f"Holm column: {block['holm_exploratory']['method']}",
        "Caption: exactly one comparison is pre-specified and confirmatory -- the paired AUROC "
        "difference margin - confidence in the primary setting (noiseless, L=3, 1024 shots). "
        "Picking the top of 13 signals is an exploratory procedure, and every other row of this "
        "table is exploratory: the Holm-adjusted p-values apply to that exploratory family only. "
        "Every interval resamples instances while the trained models stay fixed, so each interval "
        "is sampling uncertainty conditional on the trained models and carries no re-training "
        "variation. No equivalence or non-inferiority test is performed. "
        + (f"Signals absent from E0's dump and therefore excluded: "
           f"{', '.join(s0['signals_missing_of_13'])}; aggregate-only values are not mixed in."
           if s0["signals_missing_of_13"] else
           f"All {len(X.SIGNAL_ORDER)} signals were obtained instance-wise from E0's dump.")
        + " " + SAME_COST_PAIR_NOTE + f" Cost column source: {COST_AXIS_SOURCE}.",
    ]
    return "\n".join(lines)


def table6(block: dict) -> str:
    seeds = sorted(block["per_seed"])
    lines = [
        f"Table 6. Selective risk at the frozen operating points -- setting `{block['tag']}`, "
        f"split `{block['eval_split']}`. AUXILIARY analysis (not confirmatory).",
        "",
        "| signal | operating point | target coverage | achieved coverage | n selected | "
        "selective risk | selective accuracy |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in block["per_seed"][seeds[0]]["operating_points"]:
        for i, _ in enumerate(block["per_seed"][seeds[0]]["operating_points"][name]):
            rows = [block["per_seed"][s]["operating_points"][name][i] for s in seeds
                    if name in block["per_seed"][s]["operating_points"]]
            r0 = rows[0]
            if not r0.get("defined", False):
                lines.append(f"| {name} | {r0['op_point']} | {_f(r0['target_coverage'], 3)} | "
                             "undefined | 0 | undefined | undefined |")
                continue
            lines.append(
                f"| {name} | {r0['op_point']} | {_f(r0['target_coverage'], 3)} | "
                f"{_f(X.agg([r['achieved_coverage'] for r in rows])['mean'], 3)} | "
                f"{_f(X.agg([r['n_selected'] for r in rows])['mean'], 1)} | "
                f"{_f(X.agg([r['selective_risk'] for r in rows])['mean'])} | "
                f"{_f(X.agg([r['selective_accuracy'] for r in rows])['mean'])} |")
    lines += [
        "",
        "Caption: target and achieved coverage are printed side by side because thresholds are set "
        "on dev only and different signals land on different achieved coverages; a risk comparison "
        "across signals must be read together with the achieved coverage. The `c_star_dev` "
        "operating point is per-seed and is left undefined when the dev break-even coverage was "
        "not achieved, rather than silently replaced. Values are means over the seeds available.",
    ]
    return "\n".join(lines)


def table7(block: dict) -> str:
    seeds = sorted(block["per_seed"])
    lines = [
        f"Table 7. AURC and E-AURC, both variants -- setting `{block['tag']}`, split "
        f"`{block['eval_split']}`. AUXILIARY analysis (not confirmatory).",
        "",
        "| signal | AURC (literature std) | E-AURC (literature std) | optimal baseline AURC | "
        "AURC (operation faithful) | E-AURC (operation faithful) | optimal baseline AURC |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in block["per_seed"][seeds[0]]["aurc"]:
        rows = [block["per_seed"][s]["aurc"][name] for s in seeds
                if name in block["per_seed"][s]["aurc"]]
        g = lambda v, k: X.agg([r[v][k] for r in rows])["mean"]       # noqa: E731
        lines.append(
            f"| {name} | {_f(g('literature_standard', 'aurc'))} | "
            f"{_f(g('literature_standard', 'e_aurc'))} | "
            f"{_f(g('literature_standard', 'aurc_optimal_baseline'))} | "
            f"{_f(g('operation_faithful', 'aurc'))} | "
            f"{_f(g('operation_faithful', 'e_aurc'))} | "
            f"{_f(g('operation_faithful', 'aurc_optimal_baseline'))} |")
    lines += [
        "",
        "Caption: variant (a) 'literature standard' integrates the full-resolution curve produced "
        "by the evaluation split's own score ranking; variant (b) 'operation faithful' sweeps dev "
        "quantiles at 1/n_dev intervals, which is the rule the paper deploys. The two can differ "
        "and are reported under their own names. E-AURC is the variant's AURC minus the "
        "optimal-ranking AURC on the same correctness vector, and that baseline is printed.",
    ]
    return "\n".join(lines)


def conclusion_sentence(block: dict) -> str:
    """The one-sentence conclusion of v02 section 5, with the two axes kept apart."""
    agg = block["seed_level"].get(REFERENCE_SIGNAL)
    if agg is None:
        return "confidence is absent from this dump; the confirmatory comparison cannot be made."
    src = agg.get("interval_used", {})
    delta = agg["delta_over_seeds"]["mean"]
    lo, hi = src.get("ci_low"), src.get("ci_high")
    excl = bool(src.get("ci_excludes_zero"))
    direction = ("margin is higher than confidence" if (excl and (delta or 0) > 0)
                 else "margin is lower than confidence" if excl
                 else "the direction is not established")
    over = abs(delta) > E2.DELTA_REFERENCE_AUROC if delta is not None else False
    if lo is None or not np.isfinite(lo):
        return (f"In setting `{block['tag']}` on the `{block['eval_split']}` split the paired "
                f"difference is delta = {_f(delta)}, but no interval could be formed "
                f"({src.get('why', 'reason unavailable')}), so no judgement is emitted.")
    n_models = src.get("n_seeds", len(block["per_seed"]))
    target = (E2.SEED_TARGET if src.get("how") == "bootstrap_over_seeds"
              else f"sampling uncertainty conditional on the {n_models} trained model(s); "
                   "re-training variation is not propagated")
    ps = agg.get("per_seed_judgement_summary", {})
    per_seed_clause = ""
    if src.get("how") == "bootstrap_over_seeds":
        per_seed_clause = (
            f" The primary readout at this split is the per-seed paired instance interval: of "
            f"{ps.get('n_seeds_with_interval', 0)} seeds, {ps.get('n_margin_higher', 0)} place "
            f"margin higher, {ps.get('n_other_higher', 0)} place confidence higher and "
            f"{ps.get('n_direction_not_established', 0)} do not establish a direction; the "
            "seed-mean interval quoted above is a descriptive spread because the seeds do not "
            "share one evaluation split.")
    return (
        f"In the {'primary' if block['is_primary_setting'] else 'auxiliary'} setting "
        f"`{block['tag']}` on the `{block['eval_split']}` split, the paired AUROC difference "
        f"margin - confidence is delta = {_f(delta)} with a 95% interval [{_f(lo)}, {_f(hi)}] "
        f"({src.get('how', 'n/a')}). The interval "
        f"{'excludes' if excl else 'contains'} 0, so {direction}. The point estimate "
        f"{'exceeds' if over else 'does not exceed'} the pre-specified reference width "
        f"{E2.DELTA_REFERENCE_AUROC}. Inference target of this interval: {target}"
        f"{per_seed_clause} No equivalence claim is made."
    )


# --------------------------------------------------------------------------------------
# one (tag, split) block
# --------------------------------------------------------------------------------------
def resolve_primary_split(entries: dict, requested: str | None, splits: list) -> dict:
    """Which evaluation split carries the confirmatory judgement.

    v02 section 5 places it on **test** ("확증 판정은 1차 설정의 test에서만 한다"), which exists only
    once E1 has produced the external-test dump.  When no test dump is available the judgement falls
    back to `val` and that substitution is stated in the output rather than left implicit.
    """
    have = sorted({sp for s in entries.values() for sp in s if sp != "dev"})
    if requested:
        return {"split": requested, "as_designed": requested == "test",
                "note": f"--primary-split {requested} was given explicitly",
                "splits_available": have}
    if "test" in have and "test" in splits:
        return {"split": "test", "as_designed": True,
                "note": "the external test dump is available, as v02 section 5 specifies",
                "splits_available": have}
    return {
        "split": "val", "as_designed": False, "splits_available": have,
        "note": "v02 section 5 places the confirmatory judgement on the test split, but no test "
                "dump of the primary setting is available, so it is made on `val` instead; the "
                "test-based judgement remains pending E1 and this substitution must be stated "
                "wherever the number is quoted",
    }


def run_block(tag: str, entries: dict, eval_split: str, n_boot: int, do_delong: bool,
              is_primary_setting: bool, primary_split: str = "val",
              dev_entries: dict | None = None) -> dict | None:
    loaded, per_seed = {}, {}
    for seed in sorted(entries):
        d = load_pair(entries[seed], eval_split,
                      dev_entry=(dev_entries or {}).get(seed))
        if d is None:
            continue
        row = analyse_seed(d, seed, n_boot, do_delong)
        if "error" in row:
            # a dump without `margin` cannot anchor the paired comparison; it is skipped and the
            # fact is surfaced rather than crashing the whole block
            per_seed.setdefault("_errors", {})[seed] = row["error"]       # type: ignore[index]
            continue
        loaded[seed] = d
        per_seed[seed] = row
    errors = per_seed.pop("_errors", None)
    if not per_seed:
        return None
    others = [n for n in per_seed[min(per_seed)]["signals_compared"] if n != PRIMARY_SIGNAL]
    cluster_ok = common_split_check(loaded, eval_split)
    block = {
        "tag": tag, "eval_split": eval_split,
        "is_primary_setting": bool(is_primary_setting),
        "is_primary_split": eval_split == primary_split,
        "role": ("confirmatory" if is_primary_setting and eval_split == primary_split
                 else "auxiliary"),
        "seeds": sorted(per_seed), "per_seed": per_seed,
        "seeds_skipped": errors,
        "split_caveat": ("`dev` is the threshold source, so evaluating on it is circular; these "
                         "numbers are diagnostic only and must not be quoted as performance"
                         if eval_split == "dev" else None),
        "common_evaluation_split": cluster_ok,
        "seed_level": {n: aggregate_signal(loaded, per_seed, n, eval_split, n_boot, cluster_ok)
                       for n in others},
    }
    # Holm over the exploratory family.  v02 section 2.3 specifies the **instance**-bootstrap
    # p-values as the input ("인스턴스 부트스트랩 p값에 Holm 보정을 적용한 값을 병기"), which is also
    # the only p here with real resolution: a seed-level resample of three to five points cannot
    # produce a small p honestly.  When the seeds share one evaluation split the cluster bootstrap
    # supplies one instance-level p per signal; otherwise each seed has its own, and the table
    # carries the most conservative (largest) adjusted value across seeds, labelled as such.
    # The pre-specified margin-vs-confidence comparison is excluded from the family so the
    # confirmatory test is not penalised by the exploratory search.
    expl = [n for n in others if n != REFERENCE_SIGNAL]
    per_seed_holm = {
        str(s): E2.holm({n: per_seed[s]["paired_vs_margin"].get(n, {})
                          .get("unstratified", {}).get("bootstrap_p_two_sided") for n in expl})
        for s in sorted(per_seed)}
    if cluster_ok["common"]:
        fam = {n: block["seed_level"][n].get("bootstrap_cluster", {}).get("bootstrap_p_two_sided")
               for n in expl}
        block["holm_exploratory"] = E2.holm(fam)
        block["holm_exploratory"]["level"] = (
            "cluster instance-bootstrap p-values (one per signal; the seeds share one evaluation "
            "split)")
    else:
        pooled = {}
        for n in expl:
            vals = [per_seed_holm[k]["adjusted"].get(n) for k in per_seed_holm]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            pooled[n] = max(vals) if vals else None
        block["holm_exploratory"] = {
            "adjusted": pooled, "family_size": len(expl),
            "method": "Holm applied within each seed on that seed's paired instance-bootstrap "
                      "two-sided p-values; the value shown is the maximum (most conservative) "
                      "adjusted p across seeds",
            "level": "per-seed instance-bootstrap p-values, summarised by the across-seed maximum",
            "why_not_pooled": "the seeds do not share one evaluation split, so there is no single "
                              "instance-level p per signal; the across-seed maximum is reported "
                              "instead of inventing a pooled p-value",
        }
    block["holm_exploratory"]["p_convention"] = E2.P_CONVENTION
    block["holm_exploratory"]["excluded_from_family"] = [REFERENCE_SIGNAL]
    block["holm_exploratory"]["scope"] = (
        "exploratory comparisons only; the pre-specified confirmatory comparison is not a member")
    block["holm_exploratory"]["per_seed"] = per_seed_holm
    holm_adj = block["holm_exploratory"]["adjusted"]
    block["tables_markdown"] = {"table5": table5(block, holm_adj), "table6": table6(block),
                                "table7": table7(block)}
    block["conclusion_sentence"] = conclusion_sentence(block)
    return block


# --------------------------------------------------------------------------------------
# self-check: the vectorised bootstrap must reproduce E0's reference implementation
# --------------------------------------------------------------------------------------
def selfcheck(n_boot: int = 300) -> dict:
    rng = np.random.default_rng(11)
    n = 150
    c = rng.random(n) < 0.78
    a = rng.random(n) + 0.3 * c
    b = np.round(rng.random(n) * 40) / 40 + 0.25 * c        # heavy ties, like quantised margin
    ref = X.auroc_ci_paired(a, b, c, np.random.default_rng(E2.BOOTSTRAP_STREAM_OFFSET),
                            n_boot=n_boot)
    mine = E2.paired_auroc_bootstrap(a, b, c, np.random.default_rng(E2.BOOTSTRAP_STREAM_OFFSET),
                                     n_boot=n_boot)
    checks = {
        "auroc_point_matches_sqa_core": abs(mine["auroc_a"] - ref["auroc_a"]) == 0.0
                                        and abs(mine["auroc_b"] - ref["auroc_b"]) == 0.0,
        "ci_low_max_abs_err": abs(mine["ci_low"] - ref["ci_low"]),
        "ci_high_max_abs_err": abs(mine["ci_high"] - ref["ci_high"]),
        "n_boot_valid_matches": mine["n_boot_valid"] == ref["n_boot_valid"],
    }
    # the batched AUROC must equal sqa_core.auroc draw by draw on the identity resample
    idx = np.arange(n)[None, :]
    checks["identity_resample_matches"] = (
        abs(float(E2.auroc_batch(b, c, idx)[0]) - S.auroc(b, c)) == 0.0)
    # Holm sanity
    h = E2.holm({"x": 0.01, "y": 0.02, "z": 0.60})["adjusted"]
    checks["holm_monotone"] = h["x"] <= h["y"] <= h["z"]
    checks["holm_values"] = h
    # the two-axis judgement must never emit a combined verdict or a forbidden word
    j = E2.judge_two_axis(0.03, -0.01, 0.07, "margin", "confidence")
    # the emitted statements must carry no equivalence or superlative claim; the `equivalence_
    # testing` field is the explicit disclaimer and is excluded from the scan on purpose
    emitted = " ".join([j["axis_A_statistical_direction"]["statement"],
                        j["axis_B_reference_width"]["statement"],
                        str(j["combined_verdict"])]).lower()
    checks["no_combined_verdict"] = j["combined_verdict"] is None
    checks["scanned_statements"] = emitted
    checks["no_equivalence_vocabulary"] = not any(w in emitted for w in E2.FORBIDDEN_WORDS)
    checks["axis_a_when_ci_spans_zero"] = j["axis_A_statistical_direction"]["verdict"]
    checks["axis_b_when_point_over_delta"] = j["axis_B_reference_width"]["point_exceeds"]
    # a one-seed resample must refuse rather than return a zero-width interval that looks as if it
    # excluded zero
    checks["seed_bootstrap_refuses_single_seed"] = (
        E2.bootstrap_over_seeds([0.0161], np.random.default_rng(1), n_boot=50)["available"]
        is False)
    checks["seed_bootstrap_runs_with_two_seeds"] = (
        E2.bootstrap_over_seeds([0.01, 0.02], np.random.default_rng(1), n_boot=50)["available"]
        is True)
    # bootstrap_cluster: one resample must drive every seed, so replicating the same seed k times
    # has to return the single-seed interval rather than a narrower one
    trip1 = [(a, b, c)]
    trip3 = [(a, b, c)] * 3
    cl1 = E2.bootstrap_cluster(trip1, np.random.default_rng(5), n_boot=n_boot)
    cl3 = E2.bootstrap_cluster(trip3, np.random.default_rng(5), n_boot=n_boot)
    checks["cluster_identical_seeds_give_identical_ci"] = (
        abs(cl1["ci_low"] - cl3["ci_low"]) == 0.0 and abs(cl1["ci_high"] - cl3["ci_high"]) == 0.0)
    checks["cluster_point_is_seed_mean"] = abs(cl3["delta_seed_mean"]
                                               - (S.auroc(a, c) - S.auroc(b, c))) < 1e-12
    checks["cluster_rejects_misaligned_seeds"] = False
    try:
        E2.bootstrap_cluster([(a, b, c), (a[:-1], b[:-1], c[:-1])],
                             np.random.default_rng(5), n_boot=10)
    except ValueError:
        checks["cluster_rejects_misaligned_seeds"] = True
    checks["cluster_inference_target_is_conditional"] = (
        "re-training variation is not propagated" in cl3["inference_target"])
    passed = bool(checks["seed_bootstrap_refuses_single_seed"]
                  and checks["seed_bootstrap_runs_with_two_seeds"]
                  and checks["cluster_identical_seeds_give_identical_ci"]
                  and checks["cluster_point_is_seed_mean"]
                  and checks["cluster_rejects_misaligned_seeds"]
                  and checks["cluster_inference_target_is_conditional"]
                  and checks["auroc_point_matches_sqa_core"]
                  and checks["ci_low_max_abs_err"] == 0.0 and checks["ci_high_max_abs_err"] == 0.0
                  and checks["n_boot_valid_matches"] and checks["identity_resample_matches"]
                  and checks["holm_monotone"] and checks["no_combined_verdict"]
                  and checks["no_equivalence_vocabulary"]
                  and checks["axis_a_when_ci_spans_zero"] == "direction_not_established"
                  and checks["axis_b_when_point_over_delta"] is True)
    return {"passed": passed, "n_boot": n_boot, "checks": checks,
            "criterion": "the vectorised paired bootstrap must reproduce "
                         "p1_core_ext.auroc_ci_paired bit-identically on the same random stream"}


# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E2: paired signal comparison and abstention metrics")
    ap.add_argument("--primary-tag", default=None,
                    help="E0 dump tag of the primary setting (noiseless L=3, 1024 shots)")
    ap.add_argument("--aux-tag", action="append", default=[],
                    help="additional E0 dump tags to analyse as auxiliary settings")
    ap.add_argument("--all-tags", action="store_true", help="analyse every discovered tag")
    ap.add_argument("--splits", nargs="+", default=["val", "test"],
                    help="evaluation splits to analyse (dev is always the threshold source); "
                         "splits absent from a dump are skipped")
    ap.add_argument("--dev-tag", default=None,
                    help="tag whose per-seed dev dump supplies the thresholds for an "
                         "evaluation-only dump such as E1's external test (same seed, same "
                         "trained model, same preprocessing state)")
    ap.add_argument("--primary-split", default=None,
                    help="split carrying the confirmatory judgement (default: test if the primary "
                         "setting has a test dump, else val with the substitution stated)")
    ap.add_argument("--boot", type=int, default=E2.N_BOOT_DEFAULT)
    ap.add_argument("--no-delong", action="store_true")
    ap.add_argument("--out", default=None, help="output JSON path (default results/p1_e2_<tag>.json)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reason", default="")
    ap.add_argument("--selfcheck", action="store_true", help="run the estimator checks and exit")
    args = ap.parse_args(argv)

    if args.selfcheck:
        r = selfcheck()
        print(json.dumps(r, indent=2, default=X._json_default))
        return 0 if r["passed"] else 1

    t0 = time.time()
    found = discover_dumps()
    if not found:
        print(f"no instance dumps in {X.INSTANCES_DIR}; E0 must run first", file=sys.stderr)
        return 2
    primary = pick_primary_tag(found, args.primary_tag)
    if args.primary_tag and primary is None:
        print(f"requested --primary-tag {args.primary_tag!r} not found; available: "
              f"{sorted(found)}", file=sys.stderr)
        return 2
    tags = ([t for t in sorted(found)] if args.all_tags
            else [t for t in ([primary] + args.aux_tag) if t])
    tags = [t for t in dict.fromkeys(tags) if t in found]
    if not tags:
        print(f"no usable tag; available: {sorted(found)}", file=sys.stderr)
        return 2

    psplit = resolve_primary_split(found[primary or tags[0]], args.primary_split, args.splits)
    if args.dev_tag and args.dev_tag not in found:
        print(f"requested --dev-tag {args.dev_tag!r} not found; available: {sorted(found)}",
              file=sys.stderr)
        return 2
    dev_entries = found.get(args.dev_tag) if args.dev_tag else None
    blocks = []
    for tag in tags:
        for sp in args.splits:
            b = run_block(tag, found[tag], sp, args.boot, not args.no_delong, tag == primary,
                          primary_split=psplit["split"],
                          dev_entries=None if tag == args.dev_tag else dev_entries)
            if b is not None:
                blocks.append(b)
    if not blocks:
        print("no (tag, split) block could be analysed", file=sys.stderr)
        return 2

    out_name = args.out or f"p1_e2_{primary or tags[0]}.json"
    out_path = Path(out_name) if Path(out_name).is_absolute() else X.RESULTS / Path(out_name).name
    book = X.guard_output(out_path, force=args.force, reason=args.reason)

    conf = next((b for b in blocks if b["role"] == "confirmatory"), None)
    payload = {
        "experiment": "p1_e2_paired_signals",
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 5 (E2); statistics section 2.3",
        "addresses": ["M4", "P1-2", "review section 8 wording", "Table VI caption"],
        "quantum_re_execution": False,
        "model_retraining": False,
        "analysis_only": "every number here is recomputed from E0's instance dumps",
        "inference_scope": {
            "confirmatory_setting": "noiseless, n_layers=3, shots=1024 (primary); the noise and "
                                    "low-shot settings are auxiliary",
            "confirmatory_metric": "paired AUROC difference margin - confidence (one metric only)",
            "confirmatory_comparison_count": 1,
            "primary_tag_used": primary,
            "confirmatory_split": psplit,
            "interval_inference_target": E2.CLUSTER_TARGET,
            "models_held_fixed": True,
            "retraining_variation_propagated": False,
            "equivalence_testing": E2.EQUIVALENCE_STATEMENT,
            "sign_test_role": E2.SIGN_TEST_FLOOR_NOTE,
            "cost_axis_source": COST_AXIS_SOURCE,
            "same_cost_pair": SAME_COST_PAIR_NOTE,
        },
        "config": {"n_boot": args.boot, "alpha": 0.05,
                   "delta_reference_auroc": E2.DELTA_REFERENCE_AUROC,
                   "rng": f"default_rng({E2.BOOTSTRAP_STREAM_OFFSET} + seed) per seed; "
                          f"default_rng({E2.BOOTSTRAP_STREAM_OFFSET}) for seed-level resampling",
                   "primary_signal": PRIMARY_SIGNAL, "reference_signal": REFERENCE_SIGNAL,
                   "splits_analysed": args.splits, "tags_analysed": tags,
                   "dev_tag": args.dev_tag, "tags_discovered": sorted(found)},
        "provenance": X.provenance_ext(
            "3way_50_25_25", rng_convention=E2.CONDITIONAL_TARGET + " | " + X.RNG_CONVENTION_LEGACY,
            rerun_count=book["rerun_count"]),
        "frozen_config": X.frozen_config(),
        "rerun_bookkeeping": book,
        "selfcheck": selfcheck(),
        "confirmatory_result": (
            {"tag": conf["tag"], "split": conf["eval_split"],
             "seed_level": conf["seed_level"].get(REFERENCE_SIGNAL),
             "conclusion_sentence": conf["conclusion_sentence"]} if conf else
            {"available": False,
             "note": "no dump of the primary setting was found, so no confirmatory judgement is "
                     "emitted; the auxiliary blocks below stand on their own"}),
        "blocks": blocks,
        "vocabulary_scan": {
            "scope": "the emitted conclusion sentences",
            "forbidden": list(E2.FORBIDDEN_WORDS),
            "hits": {b["tag"] + "/" + b["eval_split"]:
                     [w for w in E2.FORBIDDEN_WORDS if w in b["conclusion_sentence"].lower()]
                     for b in blocks},
            "clean": all(not any(w in b["conclusion_sentence"].lower()
                                 for w in E2.FORBIDDEN_WORDS) for b in blocks),
            "why": "v02 section 5 forbids 'best', 'superior', 'cheapest', 'equivalent' and "
                   "'non-inferior' in the conclusion; this scan is a mechanical guard, not a "
                   "substitute for reading the sentence",
        },
        "wall_seconds": None,
    }
    payload["wall_seconds"] = round(time.time() - t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                   default=X._json_default), encoding="utf-8")

    for b in blocks:
        print(f"\n=== {b['tag']} / {b['eval_split']} ({b['role']}) ===")
        print(b["tables_markdown"]["table5"])
        print()
        print(b["tables_markdown"]["table6"])
        print()
        print(b["tables_markdown"]["table7"])
        print(f"\nConclusion: {b['conclusion_sentence']}")
    print(f"\nwrote {X.rel(out_path)}  ({payload['wall_seconds']}s, "
          f"selfcheck passed={payload['selfcheck']['passed']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
