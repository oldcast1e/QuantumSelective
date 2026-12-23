# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/run_third_chain.py (plan v14 section 3.5 step 2).

Fast tests: the module hash table, the registry-change guard, the folder guards of both modes (nothing is written), and the
S18 certified-subset path on two seeds of sb_ts (read-only inputs, output in tmp_path) reproducing the stored S18 per-seed
values. The full dry chain on sb_ts (about 10 minutes) runs only with the environment variable S24_RUN_DRY_CHAIN=1; it
runs the runner in a subprocess into tmp_path and checks that every compared block equals the stored results and that
the files of sb_ts and sb_ctl in results/ are unchanged, then runs the verdict on the dry outputs.

No test calls the real mode on a third-dataset tag with the real results/ folder.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import run_third_chain as RC                              # noqa: E402

RES = ROOT / "results"


def test_hash_table_matches_files_and_frozen_d21():
    got = RC.check_module_hashes()
    assert len(got) == len(RC.MODULE_SHA256)
    import cc_s17_frontier_gap as S17
    for name, exp in S17.FROZEN_EXPECTED.items():
        assert RC.MODULE_SHA256[("20_analysis", name)] == exp


def test_hash_mismatch_refuses(monkeypatch):
    key = ("20_analysis", "cc_s8_fs_levels.py")
    monkeypatch.setitem(RC.MODULE_SHA256, key, "0" * 64)
    with pytest.raises(SystemExit) as e:
        RC.check_module_hashes()
    assert "REFUSED" in str(e.value) and "cc_s8_fs_levels.py" in str(e.value)


def test_registry_changes_are_limited_to_the_allowed_names():
    for info_tag, info in RC.THIRD.items():
        for items in RC.registry_plan(info_tag, info).values():
            assert all(reg in RC.ALLOWED_REGISTRIES for reg, *_ in items)
    mod = types.ModuleType("fake_mod")
    mod.__file__ = str(ROOT / "scripts" / "20_analysis" / "fake_mod.py")
    mod.PLAN = "x"
    mod.TAG_SEEDS = {"a": [0]}
    mod.TAGS = ("a",)
    changes = []
    with pytest.raises(SystemExit):
        RC.apply_registry(mod, "PLAN", "dict_set", "k", 1, changes)
    RC.apply_registry(mod, "TAG_SEEDS", "dict_set", "mg_ts", list(range(20)), changes)
    RC.apply_registry(mod, "TAGS", "seq_add", None, "mg_ts", changes)
    assert mod.TAG_SEEDS["mg_ts"] == list(range(20)) and mod.TAGS == ("a", "mg_ts")
    assert [c["name"] for c in changes] == ["TAG_SEEDS", "TAGS"] and changes[0]["old"] == "<absent>"


def test_steps_order_and_outputs():
    st = RC.steps("mg_ts", "mg_ctl")
    assert [s["name"] for s in st] == list(RC.STEP_NAMES)
    assert st[0]["argv"] == ["--mode", "main", "--tag", "mg_ts"] and st[1]["argv"][-1] == "mg_ctl"
    assert st[-1]["argv"] == ["--pair", "mg_ctl", "mg_ts"]
    for s in st:
        assert "--label" not in s["argv"] and "--out-dir" not in s["argv"] and "--results-dir" not in s["argv"]


@pytest.mark.parametrize("args,needle", [
    (["--dry-tag", "sb_ts"], "needs --out-root"),
    (["--dry-tag", "sb_ts", "--out-root", str(RES / "s24_dry_should_not_exist")], "inside results"),
    (["--tag", "mg_ts", "--out-root", "unused_out_root"], "dry mode only"),
    (["--dry-tag", "sb_ts", "--out-root", "unused_out_root", "--from-step", "S8"], "third-dataset mode only"),
    (["--tag", "mg_ts", "--no-hooks"], "dry mode only"),
    (["--tag", "mg_ts", "--hook-sha256", "S20=abc"], "NAME=<64 hex>"),
])
def test_cli_guards_write_nothing(args, needle):
    with pytest.raises(SystemExit) as e:
        RC.main(args)
    assert needle in str(e.value)
    assert not (RES / "s24_dry_should_not_exist").exists()


def test_dry_refuses_non_empty_out_root(tmp_path):
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(SystemExit) as e:
        RC.main(["--dry-tag", "sb_ts", "--out-root", str(tmp_path)])
    assert "not empty" in str(e.value)


def test_real_mode_refuses_without_dumps(monkeypatch, tmp_path):
    fake = tmp_path / "results"
    (fake / "instances").mkdir(parents=True)
    monkeypatch.setattr(RC, "RESULTS", fake)
    with pytest.raises(SystemExit) as e:
        RC.main(["--tag", "mg_ts"])
    assert "0 dumps of mg_ts" in str(e.value)
    assert sorted(p.name for p in fake.rglob("*")) == ["instances"]


def test_from_step_needs_earlier_outputs(monkeypatch, tmp_path):
    fake = tmp_path / "results"
    (fake / "instances").mkdir(parents=True)
    monkeypatch.setattr(RC, "RESULTS", fake)
    with pytest.raises(SystemExit) as e:
        RC.main(["--tag", "mg_ts", "--from-step", "S8"])
    assert "earlier step A1_main has no output" in str(e.value)
    (fake / "cc_a1_fixed_sequence_mg_ts.json").write_text("{}")
    (fake / "cc_a1_fixed_sequence_mg_ctl.json").write_text("{}")
    (fake / "cc_s8_fs_levels_mg_ts.json").write_text("{}")
    with pytest.raises(SystemExit) as e:
        RC.main(["--tag", "mg_ts", "--from-step", "S8"])
    assert "already exist" in str(e.value) and "cc_s8_fs_levels_mg_ts.json" in str(e.value)
    assert sorted(p.name for p in fake.iterdir()) == ["cc_a1_fixed_sequence_mg_ctl.json",
                                                      "cc_a1_fixed_sequence_mg_ts.json",
                                                      "cc_s8_fs_levels_mg_ts.json", "instances"]


def test_snapshot_diff_separates_chain_files_from_other_writers():
    s0 = {"cc_a1_fixed_sequence_sb_ts.json": (1, 1), "log_a1_fixed_sequence.txt": (5, 5), "other_log.txt": (1, 1)}
    # another process writes an S20 output and appends to an unrelated log: reported, not a violation
    s1 = dict(s0, **{"cc_s20_cal_selected_sb_ts.json": (3, 3), "other_log.txt": (2, 2)})
    d = RC.snapshot_diff(s0, s1, ("sb_ts", "sb_ctl"), hooks_ran=False)
    assert d["ok"] and d["other_new_files"] == ["cc_s20_cal_selected_sb_ts.json"] and d["other_changed_files"] == ["other_log.txt"]
    assert not RC.snapshot_diff(s0, s1, ("sb_ts", "sb_ctl"), hooks_ran=True)["ok"]
    # a chain output appearing, or the A1 log changing, is a violation
    s2 = dict(s0, **{"cc_s8_fs_levels_sb_ts.json": (1, 1)})
    assert RC.snapshot_diff(s0, s2, ("sb_ts", "sb_ctl"), False)["violations_new"] == ["cc_s8_fs_levels_sb_ts.json"]
    s3 = dict(s0, **{"log_a1_fixed_sequence.txt": (6, 6)})
    assert RC.snapshot_diff(s0, s3, ("sb_ts", "sb_ctl"), False)["violations_changed_or_deleted"] == ["log_a1_fixed_sequence.txt"]
    s4 = {k: v for k, v in s0.items() if k != "cc_a1_fixed_sequence_sb_ts.json"}
    assert not RC.snapshot_diff(s0, s4, ("sb_ts", "sb_ctl"), False)["ok"]


FAKE_HOOK = '''
from pathlib import Path
RESULTS = Path(r"{real}")
TAG_SEEDS = {{"sb_ts": list(range(20))}}
DATASET = {{"sb_ts": "sb"}}
MAIN_TAGS = ("q12_ts", "sb_ts")
def main(argv=None):
    tag = argv[argv.index("--tag") + 1]
    assert tag in TAG_SEEDS and tag not in MAIN_TAGS
    (RESULTS / f"cc_s20_fake_{{tag}}.json").write_text("{{}}")
'''


def test_run_hook_pinning_registration_and_dry_redirect(monkeypatch, tmp_path):
    hook_dir, real, out = tmp_path / "hooks", tmp_path / "real_results", tmp_path / "out"
    for d in (hook_dir, real, out):
        d.mkdir()
    (hook_dir / "cc_s20_cal_selected_comparator.py").write_text(FAKE_HOOK.format(real=real))
    monkeypatch.setattr(RC, "HERE", hook_dir)
    monkeypatch.syspath_prepend(str(hook_dir))
    monkeypatch.delitem(sys.modules, "cc_s20_cal_selected_comparator", raising=False)
    info = RC.THIRD["mg_ts"]
    h = RC.sha256_file(hook_dir / "cc_s20_cal_selected_comparator.py")
    # third-dataset mode: present but not pinned -> not run; wrong pin -> FAILED; nothing written
    rec = RC.run_hook("S20", "cc_s20_cal_selected_comparator", "mg_ts", info, out, False, {}, real, [], [])
    assert rec["status"].startswith("present but hash not pinned") and "imported" not in rec
    rec = RC.run_hook("S20", "cc_s20_cal_selected_comparator", "mg_ts", info, out, False, {"S20": "0" * 64}, real, [], [])
    assert rec["status"] == "FAILED" and "differs from the pinned" in rec["error"]
    assert list(out.iterdir()) == [] and list(real.iterdir()) == []
    # dry mode: runs, registers TAG_SEEDS and DATASET only, output goes to `out`, not to the module's real RESULTS
    changes, redirects = [], []
    rec = RC.run_hook("S20", "cc_s20_cal_selected_comparator", "mg_ts", info, out, True, {"S20": h}, real,
                      changes, redirects)
    assert rec["status"] == "ok" and rec["pinned"] is True, rec
    assert [c["name"] for c in changes] == ["TAG_SEEDS", "DATASET"] and rec["not_changed"] == ["MAIN_TAGS"]
    assert [o["file"] for o in rec["new_outputs"]] == ["cc_s20_fake_mg_ts.json"] and list(real.iterdir()) == []
    assert any(r["attr"] == "RESULTS" for r in redirects)
    # absent hook
    rec = RC.run_hook("S23", "cc_s23_sequential_baselines", "mg_ts", info, out, True, {}, real, [], [])
    assert rec["status"] == "absent, not run"


def test_deep_compare():
    a = {"x": [1.0, 2.0, {"y": 3, "elapsed_sec": 5}], "z": "s"}
    b = {"x": [1.0, 2.5, {"y": 3, "elapsed_sec": 9}], "z": "s"}
    r = RC.deep_compare(a, b)
    assert r["n_mismatch"] == 1 and r["max_abs_diff"] == 0.5 and r["n_leaves"] == 4


def test_s18_certified_subset_reproduces_stored_values(tmp_path):
    """Two certified sb_ts seeds through the subset path (c_lad and B computed) equal the stored S18 rows."""
    out = RC.s18_certified_subset("sb_ts", RES, tmp_path, workers=1, seeds=[0, 1])
    stored = {r["seed"]: r for r in json.loads((RES / "cc_s18_equal_coverage_shots_sb_ts.json")
                                                .read_text(encoding="utf-8"))["per_seed"]}
    assert out["config"]["seeds_used"] == [0, 1] and out["config"]["uncertified_seeds"] == []
    worst = 0.0
    for row in out["per_seed"]:
        st = stored[row["seed"]]
        assert row["M_eq"] == st["M_eq"] and row["reached"] == st["reached"]
        assert row["lambda"] == st["lambda"] and row["dshot"] == st["dshot"]
        for k in ("c_lad", "B", "r", "cov_fixed_at_M_eq"):
            worst = max(worst, abs(row[k] - st[k]))
    print(f"MEASURED subset vs stored S18 (seeds 0, 1): max |diff| {worst:.1e}")
    assert worst <= 1e-12
    assert (tmp_path / "cc_s24_s18_certified_subset_sb_ts_partial.json").exists()
    assert not list(RES.glob("cc_s24_s18_certified_subset_*"))


@pytest.mark.skipif(os.environ.get("S24_RUN_DRY_CHAIN") != "1", reason="full dry chain (~10 min): set S24_RUN_DRY_CHAIN=1")
def test_full_dry_chain_on_sb_ts_reproduces_stored(tmp_path):
    out_root = tmp_path / "dry"
    py = sys.executable
    cmd = [py, str(ROOT / "scripts" / "20_analysis" / "run_third_chain.py"), "--dry-tag", "sb_ts",
           "--out-root", str(out_root), "--no-hooks"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    rec = json.loads((out_root / "cc_s24_chain_sb_ts.json").read_text(encoding="utf-8"))
    assert rec["status"] == "ok" and rec["real_results_unchanged"] is True
    assert rec["module_hashes_unchanged"] is True and rec["imported_outside_table"] == []
    assert [s["status"] for s in rec["steps"]] == ["ok"] * len(RC.STEP_NAMES)
    for name, cmp_ in rec["comparison_with_stored"].items():
        assert cmp_["compared"] and cmp_["identical"], (name, cmp_)
    # A2 ran without the single-wire reference (third-dataset path): no G1 / G2 in the dry output
    assert set(rec["comparison_with_stored"]["A2"]["keys_only_in_stored"]) >= {"G1", "G2", "gates_summary"}
    changed = {(c["module"], c["name"]) for c in rec["registry_changes"]}
    assert ("cc_a2_real_task_gain.py", "TAG_INFO") in changed
    assert all(c["name"] in RC.ALLOWED_REGISTRIES for c in rec["registry_changes"])
    # verdict on the dry outputs equals the validation on the stored files
    import cc_s24_verdict as V
    v = V.main(["--dry-tag", "sb_ts", "--results-dir", str(out_root), "--out-dir", str(out_root)])
    ref = V.validate()["sb_ts"]
    for k in ("P1", "P2", "P3"):
        a = {x: y for x, y in v["criteria"][k].items() if x != "definition"}
        b = {x: y for x, y in ref[k].items() if x != "definition"}
        assert a == b, k
