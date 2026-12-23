# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/run_s40_chain.py (S40 analysis runner, plan v18c section 2).

Synthetic dumps only (no real result file is read or written), except the last test, which checks an existing
development run on copies of the noise-free sb_ts dumps when S40_DEV_RESULTS names its results folder.
  * registry injection: dict set and tuple add recorded with old and new values; only the allowed registries
  * the injected alpha function: signature (d, scale=None), stored alpha by int(d["seed"]), call count, foreign scale
  * auxiliary target on synthetic dumps: A1 -> S8 -> S32 (--workers 1) in a fresh folder with SHA-checked copies; every
    output carries the injected alpha (not the dump's own), the call counts are 3 per step, A1.alpha_from_dev, A1.RESULTS
    and A1.LOG_PATH are restored; a failing step restores them as well
  * N1 recount on the synthetic S8 output (undeployed reasons, first-node stops equal chain_prefix_len)
  * N2 pairs and branches; N3 extraction; paired differences
  * dump globs (audit 41b item 13), regression-record gate, command-line refusals
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import run_s40_chain as R40  # noqa: E402
import cc_a1_fixed_sequence as A1  # noqa: E402
import cc_s8_fs_levels as S8  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s32_budget_certificate as S32  # noqa: E402

SEEDS = [0, 1, 2]
N = (400, 1500, 1200)
BASE, NEW = "zzbase", "zznoisy"


def _dump(path: Path, s: int, shift: int):
    rng = np.random.default_rng(800 + s + shift)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), N):
        q = np.where(rng.random(m) < 0.55, rng.beta(0.15, 0.15, m), rng.uniform(0.25, 0.75, m)).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(R40, "SEEDS", list(SEEDS))
    monkeypatch.setattr(R40, "N_SEEDS", len(SEEDS))
    for mod in (S8, S32):
        monkeypatch.setitem(mod.TAG_SEEDS, NEW, list(SEEDS))
        monkeypatch.setitem(mod.TAG_SEEDS, BASE, list(SEEDS))


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """base_rd with the base dumps and its stored A1 alpha file; rd with the new-tag dumps (other probabilities)."""
    root = tmp_path_factory.mktemp("s40")
    base_rd, rd = root / "base", root / "new"
    for d_ in (base_rd / "instances", rd / "instances"):
        d_.mkdir(parents=True)
    rows = []
    for s in SEEDS:
        _dump(base_rd / "instances" / f"cc_{BASE}_seed{s}.npz", s, 0)
        _dump(rd / "instances" / f"cc_{NEW}_seed{s}.npz", s, 37)
        with np.load(base_rd / "instances" / f"cc_{BASE}_seed{s}.npz") as d:
            rows.append({"seed": s, "alpha": A1.alpha_from_dev(d)})
    (base_rd / f"cc_a1_fixed_sequence_{BASE}.json").write_text(json.dumps({"per_seed": rows}), encoding="utf-8")
    return {"root": root, "base_rd": base_rd, "rd": rd}


def _mods():
    return {"cc_a1_fixed_sequence": A1, "cc_s8_fs_levels": S8, "cc_s32_budget_certificate": S32,
            "cc_s17_frontier_gap": S17}


# ------------------------------------------------------------------------------------- registry
def test_apply_registry_records_old_and_new_and_rebinds_tuples():
    class M:
        __file__ = "fake_module.py"
        TAG_SEEDS = {"a": [0]}
        TAGS = ("a",)
        MAIN_TAGS = ["a"]
    ch = []
    R40.apply_registry(M, "TAG_SEEDS", "dict_set", "t", [0, 1], ch)
    R40.apply_registry(M, "TAGS", "seq_add", None, "t", ch)
    R40.apply_registry(M, "MAIN_TAGS", "seq_add", None, "t", ch)
    R40.apply_registry(M, "TAGS", "seq_add", None, "t", ch)
    assert M.TAG_SEEDS["t"] == [0, 1] and M.TAGS == ("a", "t") and M.MAIN_TAGS == ["a", "t"]
    assert ch[0]["old"] == "<absent>" and ch[0]["new"] == [0, 1]
    assert ch[1]["old"] == ["a"] and ch[1]["new"] == ["a", "t"]
    assert ch[3].get("note") == "already present, unchanged"
    with pytest.raises(SystemExit):
        R40.apply_registry(M, "LAMBDA_GRID", "dict_set", "x", 1, ch)


def test_registry_plan_covers_the_plan_steps():
    plan = R40.registry_plan("sb_ts_dn1", "sb")
    assert plan["cc_a2_real_task_gain"] == [("TAG_INFO", "dict_set", "sb_ts_dn1",
                                             {"ref": None, "dataset": "sb", "n_qubits": 8})]
    assert ("MAIN_TAGS", "seq_add", None, "sb_ts_dn1") in plan["cc_s18_equal_coverage_shots"]
    assert ("TAGS", "seq_add", None, "sb_ts_dn1") in plan["cc_s7_cost_diagnostics"]
    assert all(reg != "MAIN_TAGS" for reg, *_ in plan["cc_s32_budget_certificate"])
    assert set(plan) == {"cc_s8_fs_levels", "cc_a2_real_task_gain", "cc_s11_fine_fixed", "cc_s7_cost_diagnostics",
                         "cc_s18_equal_coverage_shots", "cc_s20_cal_selected_comparator", "cc_s32_budget_certificate"}


def test_module_table_matches_files_and_extends_run_third_chain():
    R40.check_module_hashes()
    import run_third_chain as RTC
    import run_s39_chain as R39
    for k_, v in RTC.MODULE_SHA256.items():
        assert R40.MODULE_SHA256[k_] == v
    for name in ("cc_s20_cal_selected_comparator.py", "cc_s21_fixed_only_grid.py"):
        assert R40.MODULE_SHA256[("20_analysis", name)] == R39.MODULE_SHA256[("20_analysis", name)]
    assert len(R40.MODULE_SHA256) == len(RTC.MODULE_SHA256) + 3


# ------------------------------------------------------------------------------------- injected alpha
def test_injected_function_signature_and_counts():
    c = {}
    f = R40.make_injected({0: 0.25, 1: 0.5}, 0.8, c)
    assert f({"seed": np.int64(1)}) == 0.5 and f({"seed": np.array(0)}, 0.8) == 0.25 and c["calls"] == 2
    assert f({"seed": 1}, scale=None) == 0.5
    with pytest.raises(SystemExit):
        f({"seed": 0}, 0.5)


def test_auxiliary_target_injects_stored_alpha_and_restores(tree, small):
    mods = _mods()
    alpha_src = R40.stored_alpha(tree["base_rd"], BASE, A1)
    own = {}
    for s in SEEDS:
        with np.load(tree["rd"] / "instances" / f"cc_{NEW}_seed{s}.npz") as d:
            own[s] = A1.alpha_from_dev(d)
    assert all(own[s] != alpha_src["alpha_by_seed"][s] for s in SEEDS)       # the test is informative
    folder = tree["root"] / "s40_aux" / NEW                                # "aux" is a reserved name on Windows
    orig, paths = A1.alpha_from_dev, (A1.RESULTS, A1.LOG_PATH)
    src = R40.require_dumps(tree["rd"] / "instances", NEW)
    res = R40.run_alpha_target("aux", NEW, folder, src, alpha_src, mods)
    assert res["status"] == "ok", res
    assert A1.alpha_from_dev is orig and (A1.RESULTS, A1.LOG_PATH) == paths and res["restored"]
    assert all(c["equal"] for c in res["copied_dumps"]) and len(res["copied_dumps"]) == len(SEEDS)
    for st in ("A1", "S8", "S32"):
        assert res["alpha_checks"][st] == {"n_seeds": 3, "equal_injected": True, "calls_expected": 3, "calls": 3}
    for stem in ("cc_a1_fixed_sequence", "cc_s8_fs_levels", "cc_s32_budget_certificate"):
        blob = json.loads((folder / f"{stem}_{NEW}.json").read_text(encoding="utf-8"))
        assert {int(r["seed"]): r["alpha"] for r in blob["per_seed"]} == alpha_src["alpha_by_seed"]
    rec = json.loads((folder / f"cc_s40_injected_alpha_{NEW}.json").read_text(encoding="utf-8"))
    assert rec["alpha_by_seed"] == {str(s): alpha_src["alpha_by_seed"][s] for s in SEEDS} and "0.8 x dev error" in rec["note"]
    assert (folder / "log_a1_fixed_sequence.txt").exists()
    with pytest.raises(SystemExit):                                        # a target runs once per folder
        R40.run_alpha_target("aux", NEW, folder, src, alpha_src, mods)
    # N1 recount on this S8 output (synthetic: some seeds or budgets are undeployed)
    s8 = json.loads((folder / f"cc_s8_fs_levels_{NEW}.json").read_text(encoding="utf-8"))
    n1 = R40.n1_block(A1, s8, R40.require_dumps(folder / "instances", NEW))
    for B in A1.BUDGETS:
        blk = n1["fs_d54"]["by_budget"][str(B)]
        assert blk["deployed"] + len(blk["undeployed"]) == 3
        for u in blk["undeployed"]:
            assert u["first_node_recomputed_equals_chain_prefix_len"]
            assert u["stopped_accept_count_zero"] + u["stopped_p_above_level"] == u["chains_stopped_at_first_node"]
            assert u["reason"] == ("no_certified_configuration" if u["n_certified"] == 0
                                   else "no_certified_configuration_within_budget")


def test_failing_step_restores_everything(tree, small, monkeypatch):
    monkeypatch.delitem(S8.TAG_SEEDS, NEW)                                 # S8 refuses the tag (argparse choices)
    alpha_src = R40.stored_alpha(tree["base_rd"], BASE, A1)
    orig, paths = A1.alpha_from_dev, (A1.RESULTS, A1.LOG_PATH)
    res = R40.run_alpha_target("aux", NEW, tree["root"] / "aux_fail" / NEW,
                               R40.require_dumps(tree["rd"] / "instances", NEW), alpha_src, _mods())
    assert res["status"].startswith("FAILED") and res["steps"][-1]["step"] == "S8"
    assert A1.alpha_from_dev is orig and (A1.RESULTS, A1.LOG_PATH) == paths and res["restored"]


def test_stored_alpha_must_equal_the_original_function(tree, small, tmp_path):
    bad = tmp_path / "bad"
    (bad / "instances").mkdir(parents=True)
    rows = []
    for s in SEEDS:
        p = tree["base_rd"] / "instances" / f"cc_{BASE}_seed{s}.npz"
        (bad / "instances" / p.name).write_bytes(p.read_bytes())
        with np.load(p) as d:
            rows.append({"seed": s, "alpha": A1.alpha_from_dev(d) + (1e-9 if s == 1 else 0.0)})
    (bad / f"cc_a1_fixed_sequence_{BASE}.json").write_text(json.dumps({"per_seed": rows}), encoding="utf-8")
    with pytest.raises(SystemExit, match="differs from alpha_from_dev"):
        R40.stored_alpha(bad, BASE, A1)


# ------------------------------------------------------------------------------------- N2, N3, N4 helpers
def _n2_inputs(rs, reached, cert):
    s18 = {"per_seed": [{"seed": s, "r": r, "B": 100.0 * r, "M_eq": 100.0, "reached": reached[s]}
                        for s, r in enumerate(rs) if cert[s]], "summary": {"r": {"mean": 9.0}}}
    s11 = {"per_seed": [{"seed": s, "ladder": {"certified": cert[s]}} for s in range(len(rs))]}
    return s18, s11, s11


def test_n2_pairs_exclusions_and_branches():
    rs = [0.5 + 0.01 * i for i in range(14)]
    cert = [True] * 14
    cert[3] = False
    reached = {s: s != 5 for s in range(14)}
    blk = R40.n2_block(S17, *_n2_inputs(rs, reached, cert))
    assert blk["excluded"] == {"ladder_not_certified": [3], "not_reached_at_m_cap": [5]} and blk["n_pairs"] == 12
    want = S17.summ([rs[s] for s in range(14) if s not in (3, 5)])
    assert blk["r"]["mean"] == want["mean"] and blk["r"]["ci95_t"] == want["ci95_t"]
    assert blk["interval_side_vs_1"] == "upper_below_1" and blk["s18_summary_as_written"] == {"r": {"mean": 9.0}}
    hi = R40.n2_block(S17, *_n2_inputs([2.0 + 0.01 * i for i in range(12)], {s: True for s in range(12)}, [True] * 12))
    assert hi["interval_side_vs_1"] == "lower_above_1"
    mid = R40.n2_block(S17, *_n2_inputs([0.5, 1.5] * 6, {s: True for s in range(12)}, [True] * 12))
    assert mid["interval_side_vs_1"] == "contains_1"
    few = R40.n2_block(S17, *_n2_inputs([0.5] * 9, {s: True for s in range(9)}, [True] * 9))
    assert few["interval_side_vs_1"] == "n_below_10_value_only" and few["n_pairs"] == 9
    s18, s11, a2 = _n2_inputs(rs, reached, cert)
    s18["per_seed"] = [r for r in s18["per_seed"] if r["seed"] != 7]
    with pytest.raises(SystemExit, match="no S18 row"):
        R40.n2_block(S17, s18, s11, a2)


def test_n3_extracts_test_and_cal_selected():
    per = [{"seed": s, "ladder_certified": s != 2, "g_match": {"g_test_selected": 0.01 * s, "g_cal_selected": 0.02 * s}}
           for s in range(20)]
    summ = {"g_match": {"test_selected": {"mean": 0.1, "ci95_t": [0.05, 0.15], "n_positive": 19},
                        "cal_selected": {"mean": 0.2, "ci95_t": [0.1, 0.3], "n_positive": 19}}}
    blk = R40.n3_block({"summary": summ, "per_seed": per})
    assert blk["denominator"] == 20 and blk["undefined_seeds"] == [] and blk["interval_side_vs_0"] == "above_0"
    assert blk["ladder_not_certified_seeds_value_by_definition"] == [2] and blk["cal_selected"]["mean"] == 0.2


def test_paired_differences():
    out = R40.paired(S17, {0: 1.0, 1: 2.0, 2: None, 3: 4.0}, {0: 0.5, 1: 1.0, 2: 1.0, 3: None})
    assert out["seeds"] == [0, 1] and out["excluded_new_missing"] == [2] and out["excluded_base_missing"] == [3]
    assert out["difference_new_minus_base"]["mean"] == 0.75


# ------------------------------------------------------------------------------------- globs, gate, command line
def test_dump_glob_collisions(tmp_path):
    inst = tmp_path / "instances"
    inst.mkdir()
    for n in ("cc_x_seed0.npz", "cc_x_seed1.npz", "cc_x_seedA.npz", "cc_x_dn1_seed0.npz"):
        (inst / n).write_bytes(b"0")
    files, bad = R40.tag_dumps(inst, "x")
    assert sorted(files) == [0, 1] and bad == ["cc_x_seedA.npz"]
    files, bad = R40.tag_dumps(inst, "x_dn1")
    assert sorted(files) == [0] and bad == []


def test_regression_record_gate(tmp_path):
    p = tmp_path / "rec.json"
    with pytest.raises(SystemExit, match="has not passed"):
        R40.check_regression_record(p)
    good = {"status": "ok", "gate_pass": True, "runner_sha256": R40.sha256_file(R40.THIS_FILE),
            "module_sha256_before": {f"{f}/{n}": h for (f, n), h in R40.MODULE_SHA256.items()}}
    p.write_text(json.dumps(good), encoding="utf-8")
    assert R40.check_regression_record(p)["status"] == "ok"
    for change in ({"status": "FAILED"}, {"gate_pass": False}, {"runner_sha256": "0" * 64}):
        q = tmp_path / f"rec_{len(change)}_{list(change)[0]}.json"
        q.write_text(json.dumps({**good, **change}), encoding="utf-8")
        with pytest.raises(SystemExit):
            R40.check_regression_record(q)


@pytest.mark.parametrize("argv, msg", [
    (["--stage", "chain", "--tag", "sb_ts_dn1", "--workers", "1"], "low-margin-threshold"),
    (["--stage", "chain", "--dev-tag", "zz", "--dev-base", "sb_ts", "--workers", "1", "--low-margin-threshold", "0.2",
      "--results-dir", str(ROOT / "results")], "outside the project"),
    (["--stage", "chain", "--dev-tag", "zz_seedx", "--dev-base", "sb_ts", "--workers", "1",
      "--low-margin-threshold", "0.2"], "without 'seed'"),
    (["--stage", "chain", "--tag", "sb_ts_dn1", "--dev-base", "sb_ts", "--workers", "1",
      "--low-margin-threshold", "0.2"], "--dev-base"),
    (["--stage", "regression", "--tag", "sb_ts_dn1", "--workers", "1"], "takes no tag"),
    (["--stage", "chain", "--tag", "sb_ts_dn1", "--workers", "1", "--low-margin-threshold", "0.2",
      "--results-dir", str(ROOT / "results" / "sub")], "sub-folder"),
])
def test_command_line_refusals(argv, msg):
    with pytest.raises(SystemExit, match=msg):
        R40.main(argv)


def test_workers_limited_to_two():
    with pytest.raises(SystemExit):
        R40.build_parser().parse_args(["--stage", "regression", "--workers", "4"])


# ------------------------------------------------------------------------------------- development run (optional)
@pytest.mark.skipif(not os.environ.get("S40_DEV_RESULTS"), reason="S40_DEV_RESULTS (a development run folder) not set")
def test_development_run_equals_stored_base_outputs():
    """A chain run on copies of the noise-free dumps under a made-up tag reproduces the stored base-tag outputs and its
    N4 paired differences are all zero."""
    rd = Path(os.environ["S40_DEV_RESULTS"])
    tag, base = os.environ.get("S40_DEV_TAG", "zzdevsb"), os.environ.get("S40_DEV_BASE", "sb_ts")
    res = ROOT / "results"
    keys = {"cc_a1_fixed_sequence": ("per_seed", "summary"), "cc_s8_fs_levels": ("per_seed", "summary"),
            "cc_a2_real_task_gain": ("per_seed", "P1", "margin_shape_test_pooled"),
            "cc_s11_fine_fixed": ("per_seed", "summary"), "cc_s7_cost_diagnostics": ("per_seed", "summary"),
            "cc_s18_equal_coverage_shots": ("per_seed", "summary"), "cc_s20_cal_selected": ("per_seed", "summary"),
            "cc_s32_budget_certificate": ("per_seed", "summary")}
    for stem, ks in keys.items():
        a = json.loads((rd / f"{stem}_{tag}.json").read_text(encoding="utf-8"))
        b = json.loads((res / f"{stem}_{base}.json").read_text(encoding="utf-8"))
        for k_ in ks:
            c = R40.deep_compare(a[k_], b[k_])
            assert c["n_mismatch"] == 0, (stem, k_, c["first"])
    for stem in ("cc_a1_fixed_sequence", "cc_s8_fs_levels", "cc_s32_budget_certificate"):
        a = json.loads((rd / "s40_aux" / tag / f"{stem}_{tag}.json").read_text(encoding="utf-8"))
        b = json.loads((res / f"{stem}_{base}.json").read_text(encoding="utf-8"))
        for k_ in ("per_seed", "summary"):
            assert R40.deep_compare(a[k_], b[k_])["n_mismatch"] == 0, (stem, k_)
    s = json.loads((rd / f"cc_s40_device_noise_{tag}.json").read_text(encoding="utf-8"))
    n4 = s["N4"]
    blocks = [n4["ladder_a2"][k_] for k_ in n4["ladder_a2"]] + [n4["ladder_exact_s7"][k_] for k_ in n4["ladder_exact_s7"]]
    blocks += [n4[q][sp] for q in ("full_coverage_error", "low_margin_fraction") for sp in ("dev", "cal", "test")]
    blocks += [n4[t][B][k_] for t in ("fs_d54_by_budget", "fs_d54_by_budget_aux") for B in n4[t] for k_ in n4[t][B]]
    for blk in blocks:
        d = blk["difference_new_minus_base"]
        assert blk["n_pairs"] == 0 or (d["mean"] == 0.0 and d["min"] == 0.0 and d["max"] == 0.0)
    for k_ in ("main", "base"):
        assert s["N2"][k_]["r"] == s["N2"]["base"]["r"] and s["N3"][k_]["test_selected"] == s["N3"]["base"]["test_selected"]
    assert s["N1"]["main"] == s["N1"]["base"] == s["N1"]["aux"]
    chain = json.loads((rd / f"cc_s40_chain_{tag}.json").read_text(encoding="utf-8"))
    assert chain["status"] == "ok" and chain["module_hashes_unchanged"] and chain["imported_outside_table"] == []
