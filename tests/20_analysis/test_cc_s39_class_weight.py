# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s39_class_weight.py, run_s39_chain.py and cc_s39_doc.py (S39, plan v18b sections 2 and 3).

Synthetic data only, except the end-to-end test marked by S39_E2E=1, which pairs the stored main tag sb_ts with a copy of
itself in a temporary results folder (main-tag data only; no file of a new tag is opened or analysed).
  * paired difference: mean, sd and the two-sided 95% t interval equal scipy; no interval when sd is 0 or n < 2
  * the wording rule of R3: below / above / contains 0 from the interval only; n < 10 never gets a direction
  * the two coverage conventions (all seeds with undeployed coverage 0; seeds deployed by both)
  * the R3 pair rule (both deployed, the class accepted at least once in both) and the dropped seeds by reason
  * missing cases (ga) a zero or missing class target never deploys, (na) a class without accepted input is never certified,
    (da) no deployment: pooled values and the deployed-seed mean undefined, the all-seed mean 0, "배포 없음" in the document
  * inputs with p_1 exactly 1/2: counted; the (b) target 1{p_1 >= 1/2} differs from the argmax target only there
  * the summary on synthetic rows; the document with one tag (R1 "미정") and with three tags; no dash, no Chinese character
  * the runner refuses a new tag without its merged file, a regress folder inside the workspace, a tag run without a record;
    S39 refuses an unregistered tag; the runner's module hash table equals the files
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s27_classwise_certificate as S27  # noqa: E402
import cc_s34_prior_threshold as S34  # noqa: E402
import cc_s39_class_weight as S39  # noqa: E402
import cc_s39_doc as DOC  # noqa: E402
import run_s39_chain as RUN  # noqa: E402

SEEDS = list(range(20))
ALL_BLOCKS = ("a", "a_main", "a_common", "b", "b_main", "c", "c_main")


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------- paired difference and wording
def test_paired_difference_and_t_interval_equal_scipy():
    x = [-0.031, -0.012, 0.004, -0.027, -0.018, -0.009, -0.022, -0.015, -0.006, -0.03, -0.011, -0.02]
    ps = S39.paired(x)
    a = np.asarray(x)
    lo, hi = stats.t.interval(0.95, len(a) - 1, loc=a.mean(), scale=a.std(ddof=1) / np.sqrt(len(a)))
    assert ps["n"] == len(x)
    assert ps["mean"] == pytest.approx(a.mean(), abs=1e-15)
    assert ps["sd"] == pytest.approx(a.std(ddof=1), rel=1e-12)
    assert ps["ci95_t"][0] == pytest.approx(lo, rel=1e-10) and ps["ci95_t"][1] == pytest.approx(hi, rel=1e-10)
    assert ps["wording"] == "below"


def test_wording_rule_interval_only_and_n_below_10():
    neg = [-0.05 - 0.001 * i for i in range(12)]
    pos = [0.05 + 0.001 * i for i in range(12)]
    mixed = [(-1) ** i * (0.01 + 0.001 * i) for i in range(12)]
    assert S39.paired(neg)["wording"] == "below"
    assert S39.paired(pos)["wording"] == "above"
    assert S39.paired(mixed)["wording"] == "contains_0"
    # n < 10: no direction even when every difference has the same sign and the interval excludes 0
    few = S39.paired(neg[:9])
    assert few["ci95_t"] is not None and few["ci95_t"][1] < 0
    assert few["wording"] == "n_below_10"
    assert S39.paired([])["wording"] == "n_below_10"
    # sd 0 (n >= 10): no interval, hence no direction
    zero = S39.paired([0.0] * 12)
    assert zero["ci95_t"] is None and zero["wording"] == "no_interval" and zero["status"] == "all seeds: difference 0"
    const = S39.paired([0.25] * 12)      # a binary-exact constant (S17.summ's mean of 0.02 x 12 is not exactly 0.02)
    assert const["ci95_t"] is None and const["wording"] == "no_interval"
    # n = 10 is enough for a direction
    assert S39.paired(neg[:10])["wording"] == "below"


# ------------------------------------------------------------------------------------- synthetic deployment records
def _rec(a1, e1, a0, e0, n1=40, n0=160, target=None, alpha=0.1, pol="M256"):
    n = n1 + n0
    acc = a1 + a0
    risk = (e1 + e0) / acc if acc else None
    cls = {}
    for y, (a, e, nn) in (("0", (a0, e0, n0)), ("1", (a1, e1, n1))):
        c = {"n": nn, "n_accepted": a, "n_errors_accepted": e, "coverage": a / nn,
             "error_rate_accepted": (e / a if a else None)}
        if target is not None:
            c["target"] = target[y]
            c["held"] = bool(c["error_rate_accepted"] is not None and c["error_rate_accepted"] <= target[y])
        cls[y] = c
    r = {"policy": pol, "lambda": 0.9, "dshot": 0.05, "cal_cov": acc / n, "cal_cost": 100.0, "test_cov": acc / n,
         "test_risk": risk, "test_cost": 100.0, "held": bool(risk is not None and risk <= alpha),
         "test_risk_above_alpha": bool(risk is not None and risk > alpha), "class": cls}
    if target is not None:
        r["both_classes_held"] = all(c["held"] for c in cls.values())
        r["class_risk_undefined"] = any(c["error_rate_accepted"] is None for c in cls.values())
    return r


def test_two_coverage_conventions():
    new = [_rec(10, 1, 100, 5), None, _rec(20, 2, 120, 6), None]
    main = [_rec(12, 1, 90, 5), _rec(10, 1, 100, 5), None, None]
    cp = S39.coverage_pairs(new, main)
    allv = [new[0]["test_cov"] - main[0]["test_cov"], 0.0 - main[1]["test_cov"], new[2]["test_cov"] - 0.0, 0.0]
    assert cp["all_seeds_undeployed_as_0"]["n"] == 4
    assert cp["all_seeds_undeployed_as_0"]["mean"] == pytest.approx(np.mean(allv), abs=1e-15)
    assert cp["deployed_by_both"]["n"] == 1
    assert cp["deployed_by_both"]["mean"] == pytest.approx(new[0]["test_cov"] - main[0]["test_cov"], abs=1e-15)


def test_pair_rule_drops_by_reason():
    seeds = [0, 1, 2, 3, 4]
    new = [_rec(10, 1, 100, 5), None, _rec(0, 0, 100, 5), _rec(8, 2, 100, 5), _rec(5, 1, 100, 5)]
    main = [_rec(10, 4, 100, 5), _rec(10, 1, 100, 5), _rec(10, 1, 100, 5), _rec(0, 0, 100, 5), _rec(5, 2, 100, 5)]
    pq = S39.pair_quantity(new, main, seeds, 1, "error_rate_accepted")
    assert pq["seeds"] == [0, 4]
    assert pq["n_dropped"] == {"no_deployment": 1, "no_accepted_input": 2}
    assert pq["dropped_seeds"] == {"no_deployment": [1], "no_accepted_input": [2, 3]}
    assert pq["mean"] == pytest.approx(np.mean([0.1 - 0.4, 0.2 - 0.4]), abs=1e-15)
    assert pq["wording"] == "n_below_10"
    # the same pair rule for the class coverage (plan R3: "the same computation")
    pc = S39.pair_quantity(new, main, seeds, 1, "coverage")
    assert pc["seeds"] == [0, 4] and pc["n_dropped"] == {"no_deployment": 1, "no_accepted_input": 2}


# ------------------------------------------------------------------------------------- the class-wise path on synthetic data
def _synth(rng, m):
    q = np.where(rng.random(m) < 0.5, rng.beta(0.15, 0.4, m), rng.uniform(0.1, 0.6, m)).clip(1e-6, 1 - 1e-6)
    return np.stack([1 - q, q], 1), (rng.random(m) < q).astype(int)


@pytest.fixture(scope="module")
def synth_counts():
    rng = np.random.default_rng(7)
    pc, yc = _synth(rng, 900)
    pt, yt = _synth(rng, 700)
    m, k, my, ky, cost, n_acc = S39.half_counts(pc, yc, 3)
    return {"pc": pc, "yc": yc, "pt": pt, "yt": yt, "m": m, "k": k, "my": my, "ky": ky, "cost": cost, "n_cal": len(yc)}


def test_missing_ga_zero_or_missing_target_never_deploys(synth_counts):
    s = synth_counts
    for alpha_y in ([0.0, 0.3], [0.3, 0.0], [None, 0.3], [0.3, None]):
        lv = S39.classwise_levels(s["my"], s["ky"], s["m"], s["n_cal"], s["cost"], s["pt"], s["yt"], 3, 0.2, 0.5, alpha_y, {})
        for name in S39.LEVEL_ORDER:
            assert lv[name]["n_certified"] == 0
            assert all(v is None for v in lv[name]["by_budget"].values())
        assert lv["fs_d54"]["first_node"] is not None
    # a positive control: generous targets certify and deploy at the largest budget
    lv = S39.classwise_levels(s["my"], s["ky"], s["m"], s["n_cal"], s["cost"], s["pt"], s["yt"], 3, 0.2, 0.5, [0.45, 0.45], {})
    assert lv["bonf_d360"]["n_certified"] > 0 and lv["bonf_d360"]["by_budget"]["1024"] is not None
    dep = lv["bonf_d360"]["by_budget"]["1024"]
    assert set(dep["class"]) == {"0", "1"} and dep["class"]["1"]["target"] == 0.45


def test_missing_na_class_without_accepted_input_never_certified():
    order = A1.primary_order(A1.LAMBDA_GRID)
    my = np.full((2, A1.N_CHAINS, A1.N_LAM), 60)
    ky = np.zeros_like(my)
    my[0, 3, 5] = 0                       # class 0 has no accepted input at chain 3, lambda index 5
    p, _P = S34.iu_pvalues(my, ky, [0.3, 0.3])
    assert np.isnan(p[3, 5]) and np.isfinite(np.delete(p.ravel(), 3 * A1.N_LAM + 5)).all()
    for name in S39.LEVEL_ORDER:
        cert = S34.certify(p, name, order)
        assert not cert[3, 5]
        if name.startswith("bonf"):
            assert cert.sum() == A1.N_CHAINS * A1.N_LAM - 1
    # level 1 does not certify a NaN either
    assert not A1.single_config_reject(p, 1.0)[3, 5]


def test_overall_path_equals_classwise_counts(synth_counts):
    """The overall-target path at 1/2 (block a, a_common) counts classes on the same accepted inputs."""
    s = synth_counts
    ov = S39.overall_levels(s["m"], s["k"], s["n_cal"], s["cost"], s["pt"], s["yt"], 3, 0.15, {})
    for name in S39.LEVEL_ORDER:
        for B, x in ov[name]["by_budget"].items():
            if x is None:
                continue
            assert x["class"]["0"]["n_accepted"] + x["class"]["1"]["n_accepted"] == round(x["test_cov"] * len(s["yt"]))


# ------------------------------------------------------------------------------------- p_1 exactly 1/2
def test_inputs_with_p1_exactly_half():
    p1 = np.array([0.5, 0.2, 0.9, 0.5, 0.7, 0.1, 0.5, 0.3])
    y = np.array([0, 0, 1, 1, 1, 0, 0, 1])
    p = np.stack([1 - p1, p1], 1)
    fm = S39.full_metrics(p, y)
    assert fm["n_p1_exactly_half"] == 3
    # argmax at a tie picks class 0 (np.argmax), as the training runners and A1.alpha_from_dev
    pred = p.argmax(1)
    assert list(pred[p1 == 0.5]) == [0, 0, 0]
    assert fm["acc"] == float((pred == y).mean())
    tb = S34.class_targets_tau(p, y, 0.5)               # 1{p_1 >= 1/2}: the ties are predicted 1
    ta = S27.dev_class_targets(p, y)                    # argmax: the ties are predicted 0
    assert tb != ta
    # without exact ties the two targets are identical
    p1b = np.where(p1 == 0.5, 0.5000001, p1)
    pb = np.stack([1 - p1b, p1b], 1)
    assert S34.class_targets_tau(pb, y, 0.5) == S27.dev_class_targets(pb, y)
    assert S39.full_metrics(pb, y)["n_p1_exactly_half"] == 0


def test_full_metrics_balanced_accuracy_and_nll():
    p1 = np.array([0.8, 0.3, 0.6, 0.1, 0.95])
    y = np.array([1, 0, 0, 0, 1])
    p = np.stack([1 - p1, p1], 1)
    fm = S39.full_metrics(p, y)
    assert fm["bacc"] == pytest.approx(0.5 * (2 / 3 + 1.0))
    assert fm["error_class"] == {"0": pytest.approx(1 / 3), "1": 0.0}
    assert fm["nll"] == pytest.approx(-np.mean(np.log([0.8, 0.7, 0.4, 0.9, 0.95])))


# ------------------------------------------------------------------------------------- synthetic rows, summary, document
def _levels(rec, n_cert):
    return {lv: {"level": S34.level_of(lv), "n_certified": (n_cert if rec is not None else 0),
                 "by_budget": {str(B): rec for B in S39.BUDGETS}} for lv in S39.LEVEL_ORDER}


def _d(seed, shift):
    one = {"n": 200, "acc": 0.8 + shift, "bacc": 0.7 + shift + 0.001 * seed, "nll": 0.4 - shift,
           "error_class": {"0": 0.1, "1": 0.5 - shift}, "n_p1_exactly_half": 0}
    return {sp: dict(one) for sp in ("dev", "test", "cal")}


def _row(seed, blocks, p1half=0, alpha_b=(0.08, 0.3), alpha_c=(0.1, 0.35)):
    tb = {"0": alpha_b[0], "1": alpha_b[1]}
    row = {"seed": seed, "alpha": 0.1 + 0.001 * seed, "alpha_main": 0.12, "n_cal": 200, "n_test": 200, "n_dev": 200,
           "p1_exactly_half": {"new": {"dev": p1half, "test": 0, "cal": 0}, "main": {"dev": 0, "test": 0, "cal": 0}},
           "d": {"new": _d(seed, 0.02), "main": _d(seed, 0.0)}, "checks": {}}
    for blk in ALL_BLOCKS:
        row[blk] = {"levels": _levels(blocks[blk], 7)}
    row["a"]["target"] = row["alpha"]
    row["b"].update({"alpha_class": tb, "alpha_class_argmax": tb, "targets_differ_from_argmax": p1half > 0,
                     "alpha_zero_class": any(v in (None, 0) for v in alpha_b), "no_dev_input_class": []})
    row["b_main"].update({"alpha_class": {"0": 0.07, "1": 0.31}, "alpha_zero_class": False, "stored_s27_max_abs_diff": 0.0})
    row["c"].update({"alpha_class": {"0": alpha_c[0], "1": alpha_c[1]}, "alpha_zero_class": False})
    row["c_main"].update({"tau": 0.4, "alpha_class": {"0": alpha_c[0], "1": alpha_c[1]}})
    return row


def _rows(variant: str):
    rows = []
    tgt = {"0": 0.1, "1": 0.35}
    for s in SEEDS:
        if variant == "sb":            # every block deployed; err1 lower, err0 higher, cov1 mixed, cov0 equal
            a = _rec(18 + s % 5, 2 + s % 3, 100, 10 + s % 4)
            am = _rec(20, 6 + s % 2, 100, 5)
            b = _rec(20, 4, 100, 5, target=tgt)
            c = _rec(16, 3, 90, 5, target=tgt)
        elif variant == "mg":          # (a) deployed in five seeds only: n < 10
            a = _rec(15, 2 + s % 2, 100, 6) if s < 5 else None
            am = _rec(15, 4, 100, 6)
            b = _rec(20, 4, 100, 5, target=tgt) if s < 18 else None
            c = None
        else:                          # q12: (b) and (c) deploy nowhere (plan 3 (da)); one seed with p_1 = 1/2 ties
            a = _rec(10, 1, 120, 4)
            am = _rec(10, 2, 120, 4)
            b = None
            c = None
        blocks = {"a": a, "a_main": am, "a_common": a, "b": b, "b_main": _rec(20, 5, 100, 5, target=tgt), "c": c,
                  "c_main": _rec(18, 4, 95, 5, target=tgt)}
        rows.append(_row(s, blocks, p1half=(2 if (variant == "q12" and s == 4) else 0),
                         alpha_b=((0.0, 0.3) if (variant == "q12" and s == 7) else (0.08, 0.3))))
    return rows


def _stored34(rows):
    recs = [r["c_main"]["levels"]["fs_d54"]["by_budget"]["256"] for r in rows]
    dep = [x for x in recs if x is not None]
    half = [r["a_main"]["levels"]["fs_d54"]["by_budget"]["256"] for r in rows]
    return {"levels": {"fs_d54": {"by_budget": {"256": {
        "n_deployed": len(dep),
        "test_cov_all_seeds_undeployed_as_0": S34.tsum([0.0 if x is None else x["test_cov"] for x in recs]),
        "test_cov_deployed_seeds": S34.tsum([x["test_cov"] for x in dep]), "n_seeds_alpha_zero_class": 0,
        "half_threshold_fs_d54": {"all_seeds": {"pooled": S34.pooled_block([x for x in half if x is not None])}}}}}}}


TRAINING = {"source": "synthetic", "class_weight_by_seed": {str(s): [0.62, 1.38] for s in SEEDS},
            "selected_step_by_seed": {str(s): 400 for s in SEEDS},
            "selected_step_by_dev_nll_by_seed": {str(s): (400 if s % 2 else 380) for s in SEEDS},
            "n_seeds_same_step_both_criteria": 10, "torch_threads": [1], "steps": 440, "n_qubits": 8, "select": "dev_wnll"}


def test_summary_on_synthetic_rows():
    rows = _rows("sb")
    sm = S39.summarise(rows, "sb_tsw", _stored34(rows), TRAINING)
    r3 = sm["R3"]["paired"]
    assert r3["err1"]["n"] == 20 and r3["err1"]["wording"] == "below"
    assert r3["err0"]["wording"] == "above"
    assert r3["cov1"]["wording"] == "contains_0"
    assert r3["cov0"]["wording"] == "no_interval" and r3["cov0"]["status"] == "all seeds: difference 0"
    assert sm["R1"]["value_b_fs_d54_B256_n_deployed"] == 20 and sm["R1"]["at_or_above_threshold"]
    cell = sm["blocks"]["b"]["fs_d54"]["256"]
    # b: class risk above the class target (0.35 for class 1: 4/20 = 0.2 no; 0.1 for class 0: 5/100 = 0.05 no)
    assert cell["n_test_risk_above_target"] == 0
    ca = sm["blocks"]["a"]["fs_d54"]["256"]
    assert ca["n_test_risk_above_target"] == sum(bool(r["a"]["levels"]["fs_d54"]["by_budget"]["256"]["test_risk_above_alpha"])
                                                 for r in rows)
    assert sm["d"]["test"]["bacc"]["paired_new_minus_main"]["mean"] == pytest.approx(0.02, abs=1e-12)
    # R2 counterpart recomputed from per_seed equals the synthetic stored summary
    assert sm["R2"]["s34_counterpart_recomputed_from_per_seed"]["n_deployed"] == sm["R2"]["s34_stored"]["n_deployed"]


def test_missing_da_no_deployment_and_ga_ra_lists():
    rows = _rows("q12")
    sm = S39.summarise(rows, "q12_tsw", _stored34(rows), TRAINING)
    cb = sm["blocks"]["b"]["fs_d54"]["256"]
    assert cb["n_deployed"] == 0
    assert cb["test_cov_all_seeds_undeployed_as_0"]["mean"] == 0.0
    assert cb["test_cov_deployed_seeds"]["mean"] is None
    assert cb["pooled"]["n_deployments"] == 0
    assert all(cb["pooled"]["class"][y]["pooled_error_rate_accepted"] is None for y in ("0", "1"))
    assert cb["paired_new_minus_counterpart"]["err1"]["n"] == 0
    assert cb["paired_new_minus_counterpart"]["err1"]["n_dropped"]["no_deployment"] == 20
    mc = sm["missing_cases"]
    assert mc["ga_b_seeds_alpha_zero_or_no_dev_input"] == [7]
    assert mc["ra_flagged_seeds"] == [4] and mc["ra_dev_p1_exactly_half_by_seed"]["4"] == 2
    assert mc["b_targets_differ_from_argmax_seeds"] == [4]
    assert sm["R1"]["value_b_fs_d54_B256_n_deployed"] == 0 and not sm["R1"]["at_or_above_threshold"]


def _reg_results():
    """The shape of run_s39_chain.py --regress record["regressions"] (all passed)."""
    return {"1": {"pass": True, "elapsed_sec": 150.0, "a_class_counts_vs_stored_s34": {"n_cells": 100, "pass": True},
                  "comparison_with_stored": {"cc_a1_fixed_sequence": {"per_seed": {"n_mismatch": 0}, "summary": {"n_mismatch": 0}},
                                             "cc_s8_fs_levels": {"per_seed": {"n_mismatch": 0}, "summary": {"n_mismatch": 0}}}},
            "2": {"pass": True, "elapsed_sec": 400.0,
                  "by_tag": {"sb_ts": {"n_seeds": 20, "n_pass": 20}, "mg_ts": {"n_seeds": 20, "n_pass": 20}}},
            "3": {"pass": True, "elapsed_sec": 400.0,
                  "by_tag": {t: {"n_seeds": 20, "n_pass": 20} for t in ("sb_ts", "mg_ts", "q12_ts")}},
            "s34_1": {"pass": True, "elapsed_sec": 400.0,
                      "by_tag": {t: {"n_seeds": 20, "n_equal": 20} for t in ("sb_ts", "mg_ts", "q12_ts")}}}


def _result(tag, rows):
    s39_sha = _sha(SCRIPTS / "cc_s39_class_weight.py")
    reg = _reg_results()
    return {"config": {"tag": tag, "main_tag": S39.NEW_TAGS[tag]["main"]},
            "provenance": {"created": "2026-12-08T10:00:00", "started": "2026-12-08T09:58:00", "elapsed_sec": 120.0, "workers": 2,
                           "plan_sha256": S39.PLAN_SHA256, "script_sha256": s39_sha},
            "regression": {"plan_regressions_main_tags": {"record_sha256": "0" * 64, "results": reg},
                           "a_redraw_equals_stored_S8": {"pass": True},
                           "b_main_path_equals_stored_S27": {"applies": False, "reason": "no stored S27 file"}},
            "summary": S39.summarise(rows, tag, _stored34(rows), TRAINING), "per_seed": rows}


def _write_results(folder: Path, tags):
    folder.mkdir(parents=True, exist_ok=True)
    for tag, variant in tags:
        rows = _rows(variant)
        (folder / f"cc_s39_class_weight_{tag}.json").write_text(json.dumps(S34.clean(_result(tag, rows))), encoding="utf-8")


def _forbidden(text):
    assert "—" not in text and "–" not in text
    assert not any("一" <= ch <= "鿿" for ch in text)


def test_document_one_tag_r1_undecided(tmp_path):
    _write_results(tmp_path / "results", [("sb_tsw", "sb")])
    out = tmp_path / "doc.md"
    text = DOC.main(["--out", str(out), "--results-dir", str(tmp_path / "results")])
    assert out.read_text(encoding="utf-8") == text
    _forbidden(text)
    assert "R1 판독: 미정" in text
    assert "계산 안 됨" in text                       # the other two tags
    assert "낮아졌다" in text and "높아졌다" in text and "구간이 0을 포함한다" in text
    assert "모든 시드에서 차 0" in text
    # exclusive create
    with pytest.raises(SystemExit):
        DOC.main(["--out", str(out), "--results-dir", str(tmp_path / "results")])


def test_document_three_tags_and_missing_cases(tmp_path):
    _write_results(tmp_path / "results", [("sb_tsw", "sb"), ("mg_tsw", "mg"), ("q12_tsw", "q12")])
    text = DOC.main(["--out", str(tmp_path / "doc.md"), "--results-dir", str(tmp_path / "results")])
    _forbidden(text)
    assert "R1 판독: 미정" not in text
    assert "R1 판독: 세 과제의 값은 0, 20, 18" in text and "18에 못 미치는 과제가 있으므로" in text
    assert "방향을 적지 않음 (n = 5)" in text          # mg: five pairs
    assert "배포 없음" in text                         # q12: (b), (c) without deployment
    r3_mg = text.split("**MAGIC** (새 모델 배포 시드 5/20")[1].split("**")[0]
    assert "[" not in r3_mg.split("\n")[4]             # n < 10: the value and n only, no interval
    assert "1 (4), 입력 수 합 2" in text               # (ra) flagged seed
    assert "1 (7)" in text                             # (ga) seed of (b)


def _acc_bacc(rec):
    c0, c1 = rec["class"]["0"], rec["class"]["1"]
    return 1.0 - (c0["n_errors_accepted"] / c0["n_accepted"] + c1["n_errors_accepted"] / c1["n_accepted"]) / 2.0


def test_accepted_balanced_accuracy_pairs_values_and_drops():
    """Decision D64 (na): per budget, 1 - (e0 + e1)/2 from the class counts of the (a) fs_d54 deployments, pairs only where both
    models deployed and both classes were accepted in both; dropped seeds by reason; the R3 rule for the wording."""
    rows = _rows("sb")
    rows[0]["a"]["levels"]["fs_d54"]["by_budget"]["64"] = None                         # new model: no deployment at B = 64
    rows[1]["a_main"]["levels"]["fs_d54"]["by_budget"]["128"] = None                   # main model: no deployment at B = 128
    for B in S39.BUDGETS:
        rows[2]["a"]["levels"]["fs_d54"]["by_budget"][str(B)] = _rec(0, 0, 100, 10)    # new: class 1 never accepted
    rows[3]["a_main"]["levels"]["fs_d54"]["by_budget"]["512"] = _rec(20, 4, 0, 0)       # main: class 0 not accepted at 512
    pairs = DOC.accepted_bacc_pairs(rows)
    assert sorted(pairs) == sorted(str(B) for B in S39.BUDGETS)
    for B in S39.BUDGETS:
        exp_vals, nodep, noacc = [], [], []
        for r in rows:
            x, m = r["a"]["levels"]["fs_d54"]["by_budget"][str(B)], r["a_main"]["levels"]["fs_d54"]["by_budget"][str(B)]
            if x is None or m is None:
                nodep.append(r["seed"])
            elif min(x["class"]["0"]["n_accepted"], x["class"]["1"]["n_accepted"], m["class"]["0"]["n_accepted"],
                     m["class"]["1"]["n_accepted"]) == 0:
                noacc.append(r["seed"])
            else:
                exp_vals.append(_acc_bacc(x) - _acc_bacc(m))
        p = pairs[str(B)]
        ref = S39.paired(exp_vals)
        assert p["n"] == len(exp_vals) == ref["n"]
        assert p["mean"] == pytest.approx(ref["mean"], abs=1e-15) and p["ci95_t"] == ref["ci95_t"]
        assert p["wording"] == ref["wording"]
        assert p["dropped_seeds"] == {"no_deployment": nodep, "no_accepted_input": noacc}
    assert pairs["64"]["n_dropped"] == {"no_deployment": 1, "no_accepted_input": 1}
    assert pairs["128"]["n_dropped"] == {"no_deployment": 1, "no_accepted_input": 1}
    assert pairs["512"]["n_dropped"] == {"no_deployment": 0, "no_accepted_input": 2}
    assert pairs["256"]["n"] == 19 and pairs["256"]["n_dropped"] == {"no_deployment": 0, "no_accepted_input": 1}
    # the definition on one record: 1 - (10/100 + 2/18)/2
    assert DOC.accepted_bacc(_rec(18, 2, 100, 10)) == pytest.approx(1 - (0.1 + 2 / 18) / 2, abs=1e-15)
    assert DOC.accepted_bacc(_rec(0, 0, 100, 10)) is None


def test_accepted_balanced_accuracy_rule_text():
    # n < 10 and n < 2: the value and n only, no direction, no interval
    for vals in ([0.01 * i for i in range(1, 6)], [0.03]):
        txt, word = DOC.r3_style_cell(S39.paired(vals))
        assert "[" not in txt and f"(n = {len(vals)})" in txt and word == f"방향을 적지 않음 (n = {len(vals)})"
    assert DOC.r3_style_cell(S39.paired([]))[0] == "짝 없음"
    # sd 0 with n >= 10: no interval, no direction
    txt, word = DOC.r3_style_cell(S39.paired([0.0] * 12))
    assert "[" not in txt and word.startswith("구간 없음")
    txt, word = DOC.r3_style_cell(S39.paired([0.02 + 0.001 * i for i in range(12)]))
    assert "[" in txt and word == "높아졌다"


def test_document_accepted_balanced_accuracy_table_after_full_coverage_table(tmp_path):
    _write_results(tmp_path / "results", [("sb_tsw", "sb"), ("mg_tsw", "mg")])
    text = DOC.main(["--out", str(tmp_path / "doc.md"), "--results-dir", str(tmp_path / "results")])
    _forbidden(text)
    sec5 = text.split("## 5. ")[1].split("## 6. ")[0]
    for task in ("Spambase", "MAGIC"):
        ga = sec5.index(f"**{task}**\n")
        na = sec5.index(f"**{task}: (나) 수락된 입력의 균형 정확도 짝 차이")
        assert ga < na
        # the (na) table follows the (ga) table of the same task directly: no other task header in between
        between = sec5[ga + len(task) + 4:na]
        assert "**" not in between
        block = sec5[na:].split("\n\n**")[0] if task == "Spambase" else sec5[na:]
        assert "1 - (클래스 0 오류율 + 클래스 1 오류율)/2" in block
        for B in S39.BUDGETS:
            assert f"\n| {B} | " in block
    mg = sec5[sec5.index("**MAGIC: (나)"):]
    assert mg.count("방향을 적지 않음 (n = 5)") == 5 and "15, 0" in mg


def test_document_refuses_failed_regression_and_wrong_plan_hash(tmp_path):
    res = tmp_path / "results"
    _write_results(res, [("sb_tsw", "sb")])
    p = res / "cc_s39_class_weight_sb_tsw.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["regression"]["a_redraw_equals_stored_S8"]["pass"] = False
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="regression"):
        DOC.main(["--out", str(tmp_path / "x.md"), "--results-dir", str(res)])
    d["regression"]["a_redraw_equals_stored_S8"]["pass"] = True
    d["provenance"]["plan_sha256"] = "1" * 64
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit, match="plan_sha256"):
        DOC.main(["--out", str(tmp_path / "y.md"), "--results-dir", str(res)])
    assert not (tmp_path / "x.md").exists() and not (tmp_path / "y.md").exists()


def test_document_refuses_no_result(tmp_path):
    (tmp_path / "results").mkdir()
    with pytest.raises(SystemExit, match="no S39 result"):
        DOC.main(["--out", str(tmp_path / "doc.md"), "--results-dir", str(tmp_path / "results")])


# ------------------------------------------------------------------------------------- guards of the runner and of S39
def test_runner_module_hash_table_equals_files():
    got = RUN.check_module_hashes()
    assert got["20_analysis/cc_s39_class_weight.py"] == _sha(SCRIPTS / "cc_s39_class_weight.py")


def test_runner_refuses_new_tag_without_merged_file(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, "RESULTS", tmp_path)
    (tmp_path / "instances").mkdir()
    (tmp_path / "_pieces").mkdir()
    with pytest.raises(SystemExit, match="does not exist"):
        RUN.tag_guards("sb_tsw")
    (tmp_path / "cc_sb_tsw.json").write_text(json.dumps({"complete": True, "seeds": list(range(19))}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not a complete merge"):
        RUN.tag_guards("sb_tsw")
    (tmp_path / "cc_sb_tsw.json").unlink()
    (tmp_path / "cc_sb_tsw.json").write_text(json.dumps({"complete": True, "seeds": SEEDS}), encoding="utf-8")
    with pytest.raises(SystemExit, match="dumps of sb_tsw"):
        RUN.tag_guards("sb_tsw")


def test_runner_refuses_regress_folder_inside_workspace_and_tag_without_record():
    with pytest.raises(SystemExit, match="inside"):
        RUN.main(["--regress", "--out-root", str(ROOT / "results" / "_s39_must_not_exist")])
    assert not (ROOT / "results" / "_s39_must_not_exist").exists()
    with pytest.raises(SystemExit, match="regress-record"):
        RUN.main(["--tag", "sb_tsw"])
    with pytest.raises(SystemExit):
        RUN.main(["--regress", "--out-root", "x", "--workers", "3"])


def test_s39_refuses_unregistered_tag(tmp_path):
    assert "sb_tsw" not in S39.TAG_SEEDS
    with pytest.raises(SystemExit, match="not a registered new tag"):
        S39.main(["--tag", "sb_tsw", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path),
                  "--regress-record", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit, match="not a registered new tag"):
        S39.main(["--tag", "sb_ts", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path),
                  "--regress-record", str(tmp_path / "r.json")])
    assert not any(tmp_path.iterdir())


# ------------------------------------------------------------------------------------- end to end on the stored main tag (opt-in)
@pytest.mark.skipif(os.environ.get("S39_E2E") != "1", reason="set S39_E2E=1 (about 2 minutes, reads the stored sb_ts files)")
def test_end_to_end_self_pair_sb_ts(tmp_path, monkeypatch):
    """sb_ts paired with a copy of itself under the new-tag name sb_tsw in a temporary folder: every check of S39.main passes
    against the stored S8, S27, S34 files, every paired difference is 0, (a) equals its counterpart, and the document builds."""
    src = ROOT / "results"
    res = tmp_path / "results"
    (res / "instances").mkdir(parents=True)
    for s in SEEDS:
        f = src / "instances" / f"cc_sb_ts_seed{s}.npz"
        shutil.copy2(f, res / "instances" / f.name)
        shutil.copy2(f, res / "instances" / f"cc_sb_tsw_seed{s}.npz")
    for name in ("cc_s8_fs_levels_sb_ts.json", "cc_s34_prior_threshold_sb_ts.json", "cc_s27_classwise_certificate_sb_ts.json",
                 "cc_sb_ts.json"):
        shutil.copy2(src / name, res / name)
    shutil.copy2(src / "cc_s8_fs_levels_sb_ts.json", res / "cc_s8_fs_levels_sb_tsw.json")
    merged = json.loads((src / "cc_sb_ts.json").read_text(encoding="utf-8"))
    merged.update({k: v for k, v in TRAINING.items() if k != "source"})
    (res / "cc_sb_tsw.json").write_text(json.dumps(merged), encoding="utf-8")
    rec = tmp_path / "s39_regress_record.json"
    rec.write_text(json.dumps({"status": "ok", "mode": "regress", "started": "synthetic", "regressions": _reg_results()}),
                   encoding="utf-8")
    monkeypatch.setitem(S39.TAG_SEEDS, "sb_tsw", list(SEEDS))
    monkeypatch.setitem(S39.DATASET, "sb_tsw", "sb")
    monkeypatch.setattr(S39, "load_regress_record", lambda p: json.loads(Path(p).read_text(encoding="utf-8")))
    out = S39.main(["--tag", "sb_tsw", "--results-dir", str(res), "--out-dir", str(res), "--workers", "2",
                    "--regress-record", str(rec)])
    assert sorted(out) == ["config", "per_seed", "provenance", "regression", "summary"]
    sm = out["summary"]
    for name in S39.LEVEL_ORDER:
        for B in S39.BUDGETS:
            for blk in ("a", "b"):
                c = sm["blocks"][blk][name][str(B)]
                assert c["n_deployed"] == c["counterpart"]["n_deployed"]
                pc = c["paired_new_minus_counterpart"]
                for q in ("err1", "err0", "cov1", "cov0"):
                    assert pc[q]["n"] == 0 or pc[q]["status"] == "all seeds: difference 0"
    for row in out["per_seed"]:
        assert row["a"]["levels"] == row["a_main"]["levels"]
        assert row["b"]["levels"] == row["b_main"]["levels"]
        assert row["a_common"]["target"] == row["a"]["target"]
    assert sm["d"]["test"]["bacc"]["paired_new_minus_main"]["status"] == "all seeds: difference 0"
    with pytest.raises(SystemExit, match="already exists"):
        S39.main(["--tag", "sb_tsw", "--results-dir", str(res), "--out-dir", str(res), "--regress-record", str(rec)])
    text = DOC.main(["--out", str(tmp_path / "doc.md"), "--results-dir", str(res)])
    _forbidden(text)
    assert "R1 판독: 미정" in text
