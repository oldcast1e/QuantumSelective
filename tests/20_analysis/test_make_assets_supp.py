# -*- coding: utf-8 -*-
"""Fast tests of the supplementary-asset part (S1 to S5) of scripts/40_submission/tnnls_make_assets.py.

Only synthetic inputs under tmp_path are used; nothing is read from or written to results/ and no
real result tag is touched.

    pytest tests/20_analysis/test_make_assets_supp.py -q
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as tdist

SCRIPT_DIR = Path(__file__).resolve().parents[2] / "scripts" / "40_submission"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import tnnls_make_assets as mk  # noqa: E402

# Student t quantiles t(0.975, df) written out by hand for the hand-computed checks below
T975_DF2 = 4.302653
T975_DF3 = 3.182446


# ----------------------------------------------------------------------------------------------
# (i) paired difference and t interval against hand-computed values
# ----------------------------------------------------------------------------------------------
def test_t_interval_matches_hand_computation():
    x = [0.02, 0.04, 0.06, 0.08]
    r = mk.t_interval(x)
    sd = math.sqrt(0.002 / 3.0)                  # deviations -0.03, -0.01, 0.01, 0.03: sum of squares 0.002
    half = T975_DF3 * sd / 2.0                   # n = 4
    assert r["n"] == 4
    assert r["mean"] == pytest.approx(0.05, abs=1e-12)
    assert r["sd"] == pytest.approx(sd, rel=1e-12)
    assert r["lo"] == pytest.approx(0.05 - half, abs=1e-6)
    assert r["hi"] == pytest.approx(0.05 + half, abs=1e-6)
    assert mk.t_crit(4) == pytest.approx(T975_DF3, abs=1e-6)


def test_t_interval_degenerate_sizes_give_nan_interval_not_an_error():
    one = mk.t_interval([0.3])
    assert one["n"] == 1 and one["mean"] == pytest.approx(0.3)
    assert math.isnan(one["lo"]) and math.isnan(one["hi"])
    assert mk.t_interval([])["n"] == 0
    assert mk.interval_text(float("nan"), float("nan"), 3) == "--"


def test_paired_diff_uses_only_seeds_present_in_both_and_matches_hand_value():
    a = {0: 0.50, 1: 0.70, 2: None, 3: 0.60, 4: 0.90}
    b = {0: 0.40, 1: 0.50, 2: 0.30, 3: None, 4: 0.80}
    r = mk.paired_diff(a, b)
    d = [0.10, 0.20, 0.10]                       # seeds 0, 1, 4
    m = sum(d) / 3.0
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / 2.0)
    half = T975_DF2 * sd / math.sqrt(3.0)
    assert r["seeds"] == [0, 1, 4]
    assert r["n"] == 3 and r["n_a"] == 4 and r["n_b"] == 4
    assert r["higher"] == 3
    assert r["mean"] == pytest.approx(m, abs=1e-12)
    assert r["lo"] == pytest.approx(m - half, abs=1e-6)
    assert r["hi"] == pytest.approx(m + half, abs=1e-6)
    assert r["mean_a"] == pytest.approx((0.50 + 0.70 + 0.90) / 3.0)
    assert r["mean_b"] == pytest.approx((0.40 + 0.50 + 0.80) / 3.0)


def test_paired_diff_counts_only_strictly_positive_differences():
    r = mk.paired_diff({0: 0.5, 1: 0.5, 2: 0.4}, {0: 0.5, 1: 0.4, 2: 0.5})
    assert r["n"] == 3 and r["higher"] == 1


# ----------------------------------------------------------------------------------------------
# (ii) tab_confirm prints a dash for a budget whose C2 status is not "computed"
# ----------------------------------------------------------------------------------------------
def _c2_computed(diffs, seeds):
    ti = mk.t_interval(diffs)
    return {"n": ti["n"], "mean": ti["mean"], "sd": ti["sd"], "ci_low": ti["lo"], "ci_high": ti["hi"],
            "t_crit": mk.t_crit(ti["n"]), "status": "computed", "ci_lower_above_0": ti["lo"] > 0,
            "seeds": seeds}


def _c3(fs_dep, fs_viol, bf_dep, bf_viol):
    return {"primary": {"deployed": fs_dep, "test_risk_above_alpha": fs_viol, "seeds_above_alpha": [],
                        "a1_held_false": fs_viol},
            "bonferroni": {"deployed": bf_dep, "test_risk_above_alpha": bf_viol, "seeds_above_alpha": [],
                           "a1_held_false": bf_viol}}


def _confirm_file(path: Path, tag: str = "sb_cf") -> Path:
    c2 = {
        "64": {"n": 2, "mean": 0.0123, "sd": 0.05, "ci_low": None, "ci_high": None, "t_crit": None,
               "status": "not satisfied (n < 3)", "ci_lower_above_0": False, "seeds": [20, 21]},
        "256": _c2_computed([0.02, 0.04, 0.06, 0.08], [20, 21, 22, 23]),
    }
    blk = {"tag": tag, "source": f"results/cc_a1_fixed_sequence_{tag}.json", "n_seeds": 4,
           "c1": {"n_seeds": 4, "certified_seeds_fixed_sequence": 4, "certified_seeds_bonferroni": 3,
                  "uncertified_seeds_fixed_sequence": [], "uncertified_seeds_bonferroni": [23],
                  "fixed_sequence_at_least_bonferroni": True},
           "c2_by_budget": c2,
           "c3_by_budget": {"64": _c3(2, 0, 4, 1), "256": _c3(4, 1, 4, 0)},
           "rule": {"budget": 256, "c1_holds": True, "c2_lower_end_above_0": True, "rule_holds": True}}
    doc = {"config": {"tags": [tag], "rule_budget": 256}, "provenance": {}, "tags": {tag: blk},
           "rule_holds_for_every_listed_tag": True}
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_tab_confirm_prints_a_dash_when_c2_is_not_computed(tmp_path):
    f = _confirm_file(tmp_path / "cc_s3_confirm_summary_sb_cf.json")
    entries = mk.load_confirm(mk.Sources(), [str(f)])
    assert [e["tag"] for e in entries] == ["sb_cf"]
    tex = mk.tab_confirm(entries)
    rows = {ln.split("&")[0].strip(): ln for ln in tex.splitlines() if "&" in ln}
    row64 = [c.strip() for c in rows["64"].rstrip("\\ ").split("&")]
    assert row64[1] == "2"                       # paired seeds are still printed
    assert row64[2] == "--" and row64[3] == "--"  # mean and interval are dashes
    assert row64[4:] == ["0/2", "1/4"]           # C3 is still printed
    row256 = [c.strip() for c in rows["256$^{\\dagger}$"].rstrip("\\ ").split("&")]
    assert row256[2] != "--" and row256[3].startswith("[")
    assert "pre-registered decision budget" in tex
    assert "20--23" in tex                       # seed span from the file, not hand-typed
    assert "\\begin{table}[!t]" in tex           # single-column table


def test_load_confirm_rejects_an_interval_that_disagrees_with_its_own_mean_and_sd(tmp_path):
    f = _confirm_file(tmp_path / "s.json")
    doc = json.loads(f.read_text(encoding="utf-8"))
    doc["tags"]["sb_cf"]["c2_by_budget"]["256"]["ci_high"] += 0.01
    f.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(mk.AssetError):
        mk.load_confirm(mk.Sources(), [str(f)])


def test_load_confirm_refuses_a_missing_file(tmp_path):
    with pytest.raises(mk.AssetError):
        mk.load_confirm(mk.Sources(), [str(tmp_path / "nope.json")])


# ----------------------------------------------------------------------------------------------
# (iii) the optional assets are skipped cleanly, and malformed options are refused
# ----------------------------------------------------------------------------------------------
def test_parser_defaults_give_no_confirm_summary_and_no_tscale_pairs():
    args = mk.build_parser().parse_args([])
    assert args.confirm_summary == [] and args.tscale_pairs == []
    args = mk.build_parser().parse_args(["--confirm-summary", "a.json", "b.json", "--tscale-pairs", "x_ts:x"])
    assert args.confirm_summary == ["a.json", "b.json"] and args.tscale_pairs == ["x_ts:x"]


@pytest.mark.parametrize("bad", ["sb_ts", "sb_ts:", ":sb", "a:b:c", "../x:y", "sb ts:sb", "sb_ts:sb/../q"])
def test_parse_pair_refuses_malformed_entries(bad):
    with pytest.raises(mk.AssetError):
        mk.parse_pair(bad)


def test_parse_pair_accepts_tag_and_reference():
    assert mk.parse_pair("sb_ts:sb") == ("sb_ts", "sb")


def test_main_refuses_a_malformed_pair_before_reading_any_input(monkeypatch, tmp_path):
    monkeypatch.setattr(mk, "RESULTS", tmp_path / "does_not_exist")
    with pytest.raises(mk.AssetError):
        mk.main(["--out", str(tmp_path / "out"), "--tscale-pairs", "not_a_pair"])
    assert not (tmp_path / "out").exists()


# ---- a tiny synthetic project for the S1, S2 and S5 assets -----------------------------------
def _s1_json(tag, n=6, hs=(0.0, 0.5)):
    rng = np.random.default_rng(7)
    cfg = {"tag": tag, "variants": ["orig", "relabel"], "n_seeds": n, "t_easy": 0.3, "t_hard": 2.5,
           "h": list(hs)}
    per_h, per_seed = {}, {}
    for v in cfg["variants"]:
        per_h[v], per_seed[v] = {}, {}
        for h in hs:
            g = np.round(rng.normal(0.01, 0.02, n), 4)
            m, s = float(g.mean()), float(g.std(ddof=1))
            half = float(tdist.ppf(0.975, n - 1)) * s / math.sqrt(n)
            per_h[v][str(h)] = {
                "n_seeds": n, "mean_g": m, "sd_g_ddof1": s, "ci95_t": [m - half, m + half],
                "ci95_t_excludes_0": bool(m - half > 0 or m + half < 0), "median_g": float(np.median(g)),
                "ci95_boot_pct": [m - half, m + half], "n_g_positive": int((g > 0).sum()),
                "sign_test_p_one_sided": 0.5, "n_ladder_certified": n, "n_ladder_nondominated": 0,
                "mean_alpha": 0.1, "old_aggregate": {"old_gain_abs": 0.0, "old_gain_rel": 0.0}}
            per_seed[v][str(h)] = [{"seed": i, "g": float(x), "ladder": {"certified": True}}
                                   for i, x in enumerate(g)]
    return {"config": cfg, "provenance": {}, "per_h": per_h, "per_seed": per_seed}


def _s2_json(tag, n=4):
    cfg = {"tag": tag, "n_seeds": n, "dshot_grid": [0.01, 0.05, 0.1],
           "lambda_grid": [round(0.02 + 0.03 * i, 4) for i in range(20)], "delta": 0.1,
           "level_fixed_sequence": 0.1 / 3, "level_bonferroni": 0.1 / 60,
           "order": "lambda descending (0.60 -> 0.02) in every chain, fixed a priori",
           "label": "procedure specification with part of the result already known (not a pre-specification)"}
    per_seed = []
    for i in range(n):
        fs = {"test_cov": 0.70 + 0.01 * i, "test_risk": 0.10, "alpha": 0.12, "mean_test_shots": 300.0 + i,
              "violated": False}
        bf = None if i == 0 else {"test_cov": 0.68 + 0.01 * i, "test_risk": 0.10, "alpha": 0.12,
                                  "mean_test_shots": 310.0 + i, "violated": False}
        per_seed.append({"seed": i, "alpha": 0.12, "procedures": {
            "fixed_sequence": {"n_certified": 30, "deployed": fs},
            "bonferroni": {"n_certified": 0 if bf is None else 28, "deployed": bf}}})
    fs_rows = [r["procedures"]["fixed_sequence"]["deployed"] for r in per_seed]
    bf_rows = [r["procedures"]["bonferroni"]["deployed"] for r in per_seed
               if r["procedures"]["bonferroni"]["deployed"] is not None]

    def summ(rows):
        return {"certified_seeds": len(rows), "n_seeds": n, "uncertified_seeds": [], "mean_n_certified": 30.0,
                "mean_cal_cov": 0.7, "mean_test_cov": float(np.mean([x["test_cov"] for x in rows])),
                "mean_test_risk": 0.10, "mean_alpha": 0.12, "violations": 0, "violating_seeds": [],
                "mean_test_shots": float(np.mean([x["mean_test_shots"] for x in rows])), "mean_savings": 0.7,
                "mean_ceiling_savings": 0.78, "savings_over_ceiling": 0.9, "deployed_configs": {}}

    d_cov = [per_seed[i]["procedures"]["fixed_sequence"]["deployed"]["test_cov"]
             - per_seed[i]["procedures"]["bonferroni"]["deployed"]["test_cov"] for i in range(1, n)]
    d_sh = [per_seed[i]["procedures"]["fixed_sequence"]["deployed"]["mean_test_shots"]
            - per_seed[i]["procedures"]["bonferroni"]["deployed"]["mean_test_shots"] for i in range(1, n)]
    paired = {"seeds_certified_by_both": n - 1, "seeds_only_fixed_sequence": [0], "seeds_only_bonferroni": [],
              "same_deployed_config": 0, "mean_diff_test_cov": float(np.mean(d_cov)),
              "max_diff_test_cov": max(d_cov), "min_diff_test_cov": min(d_cov),
              "mean_diff_mean_test_shots": float(np.mean(d_sh))}
    return {"config": cfg, "provenance": {}, "summary": {"fixed_sequence": summ(fs_rows),
                                                          "bonferroni": summ(bf_rows)},
            "paired": paired, "regression": {}, "per_seed": per_seed}


def _s2_drift_json(tag, n=4):
    def by(proc):
        return {k: {"mean_cov": 0.7, "mean_risk": 0.1, "mean_alpha": 0.12, "violations": 0, "n": n,
                    "max_gap": -0.01, "rows": [{"violated": False} for _ in range(n)]}
                for k in ("0.0", "0.1")}
    return {"config": {"tag": tag, "n_seeds": n, "eps_grid": [0.0, 0.1]}, "provenance": {},
            "by_eps": {"fixed_sequence": by("fs"), "bonferroni": by("bf")}}


def _metric(mean, sd, n):
    return {"mean": mean, "sd": sd, "n": n, "min": mean - sd, "max": mean + sd}


def _s5_json(tag, n=4):
    keys = ["standardized_raw:logreg", "standardized_raw:svm_rbf", "stored:vqc", "stored:pca_logreg",
            "stored:pca_svm_rbf"]
    summ = {k: {m: _metric(0.5 + 0.01 * i, 0.01, n) for m in ("test_acc", "test_bacc", "test_nll")}
            for i, k in enumerate(keys)}
    mm = {"test_acc": 0.8, "test_bacc": 0.7, "test_nll": 0.4}
    per_seed = [{"seed": i, "stored": {"vqc": mm, "pca_logreg": mm, "pca_svm_rbf": mm},
                 "raw": {"standardized_raw": {"logreg": {"test_acc": 0.8, "test_bacc": 0.72, "test_nll": 0.4},
                                              "svm_rbf": {"test_acc": 0.8, "test_bacc": 0.73, "test_nll": 0.4}}}}
                for i in range(n)]
    return {"config": {"tag": tag, "n_features_raw": 23}, "provenance": {}, "summary": summ,
            "per_seed": per_seed}


def _base_json(n_comp=4):
    return {"n_qubits": n_comp, "runs": [{"seed": 0, "train_info": {"n_layers": 3, "steps": 10},
                                          "split_meta": {"n_components": n_comp}}]}


@pytest.fixture()
def synth(monkeypatch, tmp_path):
    proj = (tmp_path / "proj").resolve()
    res = proj / "results"
    res.mkdir(parents=True)
    for tag in ("aa", "bb"):
        for name, doc in ((f"cc_e2r_perseed_{tag}.json", _s1_json(tag)),
                          (f"cc_s2_ladder_fs_{tag}.json", _s2_json(tag)),
                          (f"cc_s5_raw_classical_{tag}.json", _s5_json(tag)),
                          (f"cc_{tag}.json", _base_json())):
            (res / name).write_text(json.dumps(doc), encoding="utf-8")
    (res / "cc_s2_drift_fs_aa.json").write_text(json.dumps(_s2_drift_json("aa")), encoding="utf-8")
    monkeypatch.setattr(mk, "ROOT", proj)
    monkeypatch.setattr(mk, "RESULTS", res)
    return tmp_path / "out"


def test_supplements_skip_confirm_and_tscale_cleanly_when_options_are_absent(synth):
    out = mk.Out(synth)
    src = mk.Sources()
    r = mk.build_supplements(src, out, "aa", "bb", [], [])
    written = {p.relative_to(out.root).as_posix() for p in out.written}
    assert written == {"tables/tab_hetero.tex", "figures/fig_hetero_perseed.pdf", "tables/tab_ladder.tex",
                       "tables/tab_rawclassical.tex"}
    assert not (out.root / "tables" / "tab_confirm.tex").exists()
    assert not (out.root / "tables" / "tab_tscale.tex").exists()
    assert r["manifest"]["tables/tab_confirm.tex"].startswith("skipped")
    assert r["manifest"]["tables/tab_tscale.tex"].startswith("skipped")
    assert "--confirm-summary" in r["manifest"]["tables/tab_confirm.tex"]
    assert "--tscale-pairs" in r["manifest"]["tables/tab_tscale.tex"]
    assert r["numbers"]["s3"]["status"].startswith("skipped")
    assert r["numbers"]["s4"]["status"].startswith("skipped")
    assert set(r["numbers"]) == {"s1", "s2", "s5", "s3", "s4"}
    # only the tags that were passed are read
    assert all("aa" in k or "bb" in k for k in src.used)
    assert (out.root / "figures" / "fig_hetero_perseed.pdf").stat().st_size > 1000


def test_supplements_write_the_confirmation_table_when_a_summary_is_given(synth, tmp_path):
    f = _confirm_file(tmp_path / "cc_s3_confirm_summary_sb_cf.json")
    out = mk.Out(synth)
    r = mk.build_supplements(mk.Sources(), out, "aa", "bb", [str(f)], [])
    assert (out.root / "tables" / "tab_confirm.tex").exists()
    assert r["manifest"]["tables/tab_confirm.tex"].startswith("written")
    assert r["numbers"]["s3"]["tags"]["sb_cf"]["c2_by_budget"]["64"]["status"] == "not satisfied (n < 3)"
    assert r["numbers"]["s4"]["status"].startswith("skipped")


def test_s1_checks_catch_a_per_h_mean_that_disagrees_with_its_per_seed_rows(synth):
    p = mk.RESULTS / "cc_e2r_perseed_aa.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["per_h"]["orig"]["0.5"]["mean_g"] += 0.001
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(mk.AssetError):
        mk.S1(mk.Sources(), "aa")


def test_generated_tables_contain_no_dash_characters_in_prose(synth):
    out = mk.Out(synth)
    mk.build_supplements(mk.Sources(), out, "aa", "bb", [], [])
    for name in ("tab_hetero", "tab_ladder", "tab_rawclassical"):
        tex = (out.root / "tables" / f"{name}.tex").read_text(encoding="utf-8")
        assert "\N{EN DASH}" not in tex and "\N{EM DASH}" not in tex
        assert "significantly" not in tex and "novel" not in tex
