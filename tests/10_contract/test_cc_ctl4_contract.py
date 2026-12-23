# -*- coding: utf-8 -*-
"""Contract tests for the S28 training runner scripts/10_experiments/run_cc_ctl4.py (plan v14c section 4, audit traps 15 to 21).

Data use. Nothing is trained on real data and nothing is written under the real results/ folder. The runner is exercised on a
tiny SYNTHETIC 12-qubit split (48/30/40/50 rows, a few steps) inside pytest's tmp_path: C.RESULTS is monkeypatched, the
reference tag q12_ts is replaced by a synthetic reference folder (RC.REF_RESULTS), and RC.build_split, RC.SPLIT_SIZES and
RC.STEPS are replaced. The real results/ folder is only READ: the reference dump cc_q12_ts_seed0.npz (key list and dtypes),
the piece cc_q12_ts_seed0.json (key list) and cc_q12_ts.json (top-level keys, evr of seed 0). One test builds the real
Credit Card split of seed 0 (data CSV, no training) to check the plan's split call against the stored q12_ts labels and evr.
A module-wide fixture asserts that no file named like q12_ctl4 appeared or changed in the real results/ folder.
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "10_experiments"
for _p in (SCRIPTS, ROOT / "scripts" / "20_analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cc_core as C                       # noqa: E402
import cc_tscale as T                     # noqa: E402
import run_cc_ctl4 as RC                  # noqa: E402
import run_tscale as RT                   # noqa: E402

REAL_RESULTS = C.RESULTS
REF_DUMP = REAL_RESULTS / "instances" / "cc_q12_ts_seed0.npz"
REF_PIECE = REAL_RESULTS / "_pieces" / "cc_q12_ts_seed0.json"
REF_MERGED = REAL_RESULTS / "cc_q12_ts.json"
TINY_SIZES = {"train": 48, "dev": 30, "cal": 40, "test": 50}
TINY_STEPS = 40


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------
def _real_ctl4_snapshot() -> list:
    return sorted((str(p.relative_to(REAL_RESULTS)), p.stat().st_mtime_ns, p.stat().st_size)
                  for p in REAL_RESULTS.rglob("*q12_ctl4*") if p.is_file())


@pytest.fixture(autouse=True, scope="module")
def _real_results_untouched():
    before = _real_ctl4_snapshot()
    yield
    assert _real_ctl4_snapshot() == before, "a q12_ctl4 file in the real results/ folder was created or changed"


@pytest.fixture(autouse=True)
def _restore_state():
    nq, thr, res, ref = C.N_QUBITS, torch.get_num_threads(), C.RESULTS, RC.REF_RESULTS
    yield
    C.N_QUBITS = nq
    C.RESULTS = res
    RC.REF_RESULTS = ref
    torch.set_num_threads(thr)


def synth_split(seed: int):
    """Deterministic tiny 12-feature split with both classes in every part and a seed-dependent evr."""
    rng = np.random.default_rng(1000 + seed)

    def part(n):
        y = (rng.random(n) < 0.35).astype(np.int64)
        y[:2] = [0, 1]
        x = np.clip(rng.normal(size=(n, 12)) + 0.8 * y[:, None], -np.pi, np.pi)
        return x, y

    x_tr, y_tr = part(TINY_SIZES["train"])
    x_dev, y_dev = part(TINY_SIZES["dev"])
    x_cal, y_cal = part(TINY_SIZES["cal"])
    x_test, y_test = part(TINY_SIZES["test"])
    return C.Split(x_tr=x_tr, y_tr=y_tr, x_dev=x_dev, y_dev=y_dev, x_cal=x_cal, y_cal=y_cal, x_test=x_test, y_test=y_test,
                   meta={"seed": seed, "n_components": 12, "sizes": dict(TINY_SIZES),
                         "pos_rate": {"train": float(y_tr.mean()), "dev": float(y_dev.mean()),
                                      "cal": float(y_cal.mean()), "test": float(y_test.mean())},
                         "evr": 0.5 + 0.01 * seed})


def write_reference(ref_dir: Path, seeds, flip_label_of=None) -> Path:
    """A synthetic q12_ts folder: dumps with the real key list and dtypes (tiny arrays) and a merged JSON with the evr."""
    (ref_dir / "instances").mkdir(parents=True, exist_ok=True)
    runs = []
    for s in seeds:
        sp = synth_split(s)
        y_dev, y_cal, y_test = (sp.y_dev.astype(np.int8), sp.y_cal.astype(np.int8), sp.y_test.astype(np.int8))
        if flip_label_of == s:
            y_test = y_test.copy()
            y_test[0] = 1 - y_test[0]
        n = TINY_SIZES
        d = dict(p_exact_cal=np.full((n["cal"], 2), 0.5), y_cal=y_cal, p_exact_test=np.full((n["test"], 2), 0.5),
                 y_test=y_test, p_exact_dev=np.full((n["dev"], 2), 0.5), y_dev=y_dev,
                 p_logreg_cal=np.full((n["cal"], 2), 0.5), p_logreg_test=np.full((n["test"], 2), 0.5),
                 p_svm_cal=np.full((n["cal"], 2), 0.5), p_svm_test=np.full((n["test"], 2), 0.5),
                 weights=np.zeros((3, 12, 3)), scales=np.ones((3, 12)), seed=s, n_layers=3, readout="wire0",
                 select="nll", schema_version=T.SCHEMA_VERSION)
        with open(ref_dir / "instances" / f"cc_q12_ts_seed{s}.npz", "xb") as f:
            np.savez_compressed(f, **d)
        runs.append({"seed": s, "split_meta": {"evr": sp.meta["evr"]}})
    (ref_dir / "cc_q12_ts.json").write_text(json.dumps({"runs": runs}), encoding="utf-8")
    return ref_dir


def tiny_env(monkeypatch, res: Path, ref: Path) -> None:
    res.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(C, "RESULTS", res)
    monkeypatch.setattr(RC, "REF_RESULTS", ref)
    monkeypatch.setattr(RC, "build_split", synth_split)
    monkeypatch.setattr(RC, "SPLIT_SIZES", dict(TINY_SIZES))
    monkeypatch.setattr(RC, "STEPS", TINY_STEPS)
    assert C.RESULTS == res and REAL_RESULTS not in res.parents and res != REAL_RESULTS


def _tree(p: Path) -> set:
    return {str(q.relative_to(p)).replace("\\", "/") for q in p.rglob("*")}


def _rewrite_npz(path: Path, **changes):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d.update(changes)
    path.unlink()
    with open(path, "xb") as f:
        np.savez_compressed(f, **d)


def _edit_piece(res: Path, seed: int, fn) -> None:
    pp = res / "_pieces" / f"cc_q12_ctl4_seed{seed}.json"
    piece = json.loads(pp.read_text(encoding="utf-8"))
    fn(piece)
    pp.write_text(json.dumps(piece, indent=2), encoding="utf-8")


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    """Two seeds trained (1 first, then 0) on the tiny synthetic split; the captured log is kept."""
    base = tmp_path_factory.mktemp("ctl4_runs")
    ref = write_reference(base / "ref_results", [0, 1, 3])
    res = base / "results"
    mp = pytest.MonkeyPatch()
    nq, thr = C.N_QUBITS, torch.get_num_threads()
    log = io.StringIO()
    calls = []
    real_train = T.train_vqc_tscale

    def spy_train(split, seed, **kw):
        calls.append({"seed": seed, "kw": kw, "n_qubits": C.N_QUBITS, "threads": torch.get_num_threads()})
        return real_train(split, seed, **kw)

    try:
        tiny_env(mp, res, ref)
        mp.setattr(T, "train_vqc_tscale", spy_train)
        with contextlib.redirect_stdout(log):
            assert RC.main(["--seeds", "1"]) == 0
            assert RC.main(["--seeds", "0"]) == 0
    finally:
        mp.undo()
        C.N_QUBITS = nq
        torch.set_num_threads(thr)
    return {"base": base, "res": res, "ref": ref, "log": log.getvalue(), "calls": calls}


# ----------------------------------------------------------------------------------
# the plan's constants and calls
# ----------------------------------------------------------------------------------
def test_constants_are_the_plan_and_the_main_model_parameter_count():
    assert (RC.N_QUBITS, RC.N_COMPONENTS, RC.N_LAYERS, RC.STEPS, RC.LR, RC.BATCH, RC.READOUT, RC.THREADS) == \
        (12, 12, 4, 220, 0.08, 1024, "wire0", 4)
    assert RC.TAG == "q12_ctl4" and RC.REF_TAG == "q12_ts" and list(RC.SEEDS) == list(range(20))
    assert RC.SPLIT_SIZES == {"train": 6000, "dev": 2000, "cal": 10000, "test": 12000}
    assert RC.N_PARAMS == 144 == 4 * 12 * 3 and RC.SELECT == "nll"
    assert RT.expected_eval_steps(220) == list(range(20, 221, 20))
    assert RC.config()["train_scales"] is False and RC.config()["class_weight"] is None
    ref_piece = json.loads(REF_PIECE.read_text(encoding="utf-8"))
    assert ref_piece["train_info"]["n_params"] == RC.N_PARAMS                       # 108 weights + 36 scales
    assert ref_piece["train_info"]["torch_threads"] == RC.THREADS and ref_piece["steps"] == RC.STEPS
    assert ref_piece["train_info"]["lr"] == RC.LR and ref_piece["train_info"]["batch"] == RC.BATCH
    assert ref_piece["n_qubits"] == RC.N_QUBITS and ref_piece["readout"] == RC.READOUT


def test_runner_does_not_import_the_forbidden_modules():
    tree = ast.parse((SCRIPTS / "run_cc_ctl4.py").read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not mods & {"run_third_train", "cc_third_dataset", "run_third_pilot", "run_readout"}, mods
    assert {"cc_core", "cc_tscale", "run_tscale"} <= mods


def test_split_call_has_explicit_n_components_and_no_subsample(monkeypatch):
    seen = []
    monkeypatch.setattr(C, "build_split", lambda *a, **k: seen.append((a, k)) or "sentinel")
    assert RC.build_split(7) == "sentinel"
    assert seen == [((7,), {"n_components": 12, "subsample": None})]


def test_real_split_matches_the_q12_ts_reference_and_the_default_call_is_refused():
    if not C.CC_CSV.exists() or not REF_DUMP.exists():
        pytest.skip("real Credit Card data or the q12_ts reference dump is not available")
    sp = RC.build_split(0)
    RC.check_split(sp, 0)                                       # sizes, n_components, labels and evr of q12_ts
    assert sp.x_tr.shape == (6000, 12) and sp.meta["n_components"] == 12
    assert abs(sp.meta["evr"] - RC.reference_evr(0)) <= 1e-12
    default_call = C.build_split(0)                             # trap 15: PCA 8 components
    assert default_call.meta["n_components"] == 8
    with pytest.raises(SystemExit, match="STOP: split of q12_ctl4 seed 0 differs from the plan"):
        RC.check_split(default_call, 0)


def test_thread_environment_is_set_before_numpy_and_torch_are_imported(tmp_path):
    code = (
        "import os, sys, json\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "import run_cc_ctl4 as RC\n"
        "RC.set_threads()\n"
        "import torch\n"
        "print('JSON>' + json.dumps({'env': {v: os.environ[v] for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', "
        "'OPENBLAS_NUM_THREADS')}, 'preloaded': RC._PRELOADED, 'threads': torch.get_num_threads()}))\n")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, encoding="utf-8",
                       timeout=300, env=env, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("JSON>"))[5:])
    assert out["env"] == {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
    assert out["preloaded"] == [] and out["threads"] == 4


# ----------------------------------------------------------------------------------
# training run on the tiny synthetic split
# ----------------------------------------------------------------------------------
def test_train_calls_the_trainer_with_every_argument_explicit(tiny_runs):
    calls = tiny_runs["calls"]
    assert [c["seed"] for c in calls] == [1, 0]
    for c in calls:
        assert set(c["kw"]) == {"n_layers", "steps", "lr", "batch", "readout", "train_scales", "verbose"}
        assert c["kw"] == {"n_layers": 4, "steps": TINY_STEPS, "lr": 0.08, "batch": 1024, "readout": "wire0",
                           "train_scales": False, "verbose": False}
        assert c["n_qubits"] == 12 and c["threads"] == 4
    sig = inspect.signature(T.train_vqc_tscale)                  # the defaults that must never be relied on
    assert sig.parameters["n_layers"].default == 3 and sig.parameters["steps"].default == 440


def test_dump_keys_dtypes_equal_the_real_q12_ts_dump(tiny_runs):
    ref = np.load(REF_DUMP)
    for sd in (0, 1):
        z = np.load(tiny_runs["res"] / "instances" / f"cc_q12_ctl4_seed{sd}.npz")
        assert set(z.files) == set(ref.files), sorted(set(z.files) ^ set(ref.files))
        for k in ref.files:
            if ref[k].dtype.kind == "U":
                assert z[k].dtype.kind == "U" and str(z[k]) == str(ref[k]), k
            else:
                assert z[k].dtype == ref[k].dtype, (k, z[k].dtype, ref[k].dtype)
            assert z[k].ndim == ref[k].ndim, k
        assert z["weights"].shape == (4, 12, 3) and z["scales"].shape == (4, 12) and int(z["n_layers"]) == 4
        assert np.all(z["scales"] == 1.0) and int(z["seed"]) == sd
        assert str(z["schema_version"]) == T.SCHEMA_VERSION == "tscale-v1" and str(z["readout"]) == "wire0"
        assert len(z["y_dev"]) == 30 and len(z["y_cal"]) == 40 and len(z["y_test"]) == 50


def test_piece_keys_and_fields_equal_the_real_q12_ts_piece(tiny_runs):
    ref = json.loads(REF_PIECE.read_text(encoding="utf-8"))
    for sd in (0, 1):
        pp = tiny_runs["res"] / "_pieces" / f"cc_q12_ctl4_seed{sd}.json"
        p = json.loads(pp.read_text(encoding="utf-8"))
        assert set(p) == set(ref), sorted(set(p) ^ set(ref))
        assert set(p["train_info"]) == set(ref["train_info"])
        assert set(p["history"][0]) == set(ref["history"][0])
        assert set(p["vqc"]) == set(ref["vqc"]) and set(p["classical"]) == set(ref["classical"])
        assert p["tag"] == "q12_ctl4" and p["seed"] == sd and p["n_layers"] == 4 and p["n_qubits"] == 12
        assert p["train_scales"] is False and p["train_info"]["train_scales"] is False
        assert p["train_info"]["n_params"] == 144 and p["train_info"]["n_params_scales"] == 0
        assert p["train_info"]["torch_threads"] == 4 and p["train_info"]["scale_summary"]["all_equal_1"] is True
        assert p["dataset"] == "credit_card_uci350" and p["dataset_key"] == "cc" and p["steps"] == TINY_STEPS
        assert p["class_weight"] is False and p["readout"] == "wire0" and p["select"] == "nll"
        assert [h["step"] for h in p["history"]] == [20, 40]
        assert p["dump"] == RT._rel(RT.dump_path("q12_ctl4", sd)) or p["dump"].endswith(f"cc_q12_ctl4_seed{sd}.npz")
    assert not list((tiny_runs["res"] / "_pieces").glob("*.lock"))
    assert not list((tiny_runs["res"] / "_pieces").glob("*.part"))


def test_log_shows_development_quantities_only(tiny_runs):
    log = tiny_runs["log"]
    assert "=== S28 train tag=q12_ctl4" in log and "threads=4" in log and "OMP=4" in log and "params=144" in log
    assert log.count("selected step") == 2 and "dev NLL" in log and "dev bacc" in log and "scales fixed at 1" in log
    assert "pre-flight PASS" in log
    for forbidden in ("test_acc", "test_bacc", "cal_acc", "cal_bacc", "p_exact", "n_params\":"):
        assert forbidden not in log, forbidden


def test_verify_passes_and_writes_nothing(tiny_runs, monkeypatch, capsys):
    tiny_env(monkeypatch, tiny_runs["res"], tiny_runs["ref"])
    before = _tree(tiny_runs["res"])
    assert RC.main(["--verify", "--seeds", "0", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count(" OK") == 2 and out.strip().splitlines()[-1] == "PASS" and "threads 4" in out
    assert "scales all 1" in out and "weights (4, 12, 3)" in out
    assert _tree(tiny_runs["res"]) == before


@pytest.mark.parametrize("case,needle", [
    ("scales_not_all_one", "scales not all 1"),
    ("wrong_thread_record", "torch_threads 1 != 4"),
    ("wrong_weight_shape", "shapes weights"),
    ("checkpoint_not_argmin", "selected_step"),
    ("history_changes_argmin", "selected_step"),
    ("history_schedule", "history schedule"),
    ("p_dev_tampered", "p_exact_dev diff"),
    ("dump_label_changed", "y_test differs from the rebuilt split"),
    ("dump_key_missing", "dump keys differ"),
    ("dump_n_layers", "dump fields"),
    ("piece_steps", "frozen configuration fields"),
    ("piece_train_scales_true", "train_scales flag"),
    ("reference_label_differs", "differs from the plan"),
    ("reference_evr_differs", "differs from the plan"),
])
def test_verify_fails_on_tampering(tiny_runs, monkeypatch, capsys, tmp_path, case, needle):
    res2 = tmp_path / "results"
    ref2 = tmp_path / "ref_results"
    shutil.copytree(tiny_runs["res"], res2)
    shutil.copytree(tiny_runs["ref"], ref2)
    tiny_env(monkeypatch, res2, ref2)
    dump = res2 / "instances" / "cc_q12_ctl4_seed0.npz"
    z = dict(np.load(dump))
    if case == "scales_not_all_one":
        s = z["scales"].copy()
        s[0, 0] = 1.01
        _rewrite_npz(dump, scales=s)
    elif case == "wrong_thread_record":
        _edit_piece(res2, 0, lambda p: p["train_info"].__setitem__("torch_threads", 1))
    elif case == "wrong_weight_shape":
        _rewrite_npz(dump, weights=z["weights"][:3])
    elif case == "checkpoint_not_argmin":
        _edit_piece(res2, 0, lambda p: p["train_info"].__setitem__(
            "selected_step", 20 if p["train_info"]["selected_step"] == 40 else 40))
    elif case == "history_changes_argmin":
        def fn(p):
            other = 20 if p["train_info"]["selected_step"] == 40 else 40
            for h in p["history"]:
                if h["step"] == other:
                    h["dev_nll"] = 1e-6
        _edit_piece(res2, 0, fn)
    elif case == "history_schedule":
        _edit_piece(res2, 0, lambda p: p["history"].pop())
    elif case == "p_dev_tampered":
        p = z["p_exact_dev"].copy()
        p[0] = p[0][::-1] if p[0, 0] != p[0, 1] else np.array([0.3, 0.7])
        _rewrite_npz(dump, p_exact_dev=p)
    elif case == "dump_label_changed":
        y = z["y_test"].copy()
        y[0] = 1 - y[0]
        _rewrite_npz(dump, y_test=y)
    elif case == "dump_key_missing":
        with np.load(dump) as zz:
            d = {k: zz[k] for k in zz.files if k != "p_svm_test"}
        dump.unlink()
        with open(dump, "xb") as f:
            np.savez_compressed(f, **d)
    elif case == "dump_n_layers":
        _rewrite_npz(dump, n_layers=np.int64(3))
    elif case == "piece_steps":
        _edit_piece(res2, 0, lambda p: p.__setitem__("steps", 220))
    elif case == "piece_train_scales_true":
        _edit_piece(res2, 0, lambda p: p.__setitem__("train_scales", True))
    elif case == "reference_label_differs":
        shutil.rmtree(ref2)
        write_reference(ref2, [0, 1, 3], flip_label_of=0)
    else:
        m = json.loads((ref2 / "cc_q12_ts.json").read_text(encoding="utf-8"))
        m["runs"][0]["split_meta"]["evr"] += 1e-9
        (ref2 / "cc_q12_ts.json").write_text(json.dumps(m), encoding="utf-8")
    before = _tree(res2)
    assert RC.main(["--verify", "--seeds", "0"]) == 1
    out = capsys.readouterr().out
    assert needle in out and out.strip().splitlines()[-1] == "FAIL", out
    assert _tree(res2) == before                                  # verify never writes


def test_verify_checkpoint_ties_select_the_earlier_step(tiny_runs, monkeypatch, capsys, tmp_path):
    res2 = tmp_path / "results"
    shutil.copytree(tiny_runs["res"], res2)
    tiny_env(monkeypatch, res2, tiny_runs["ref"])
    pp = res2 / "_pieces" / "cc_q12_ctl4_seed0.json"
    piece = json.loads(pp.read_text(encoding="utf-8"))
    sel = piece["train_info"]["selected_step"]
    by_step = {h["step"]: h for h in piece["history"]}
    other = 20 if sel == 40 else 40
    by_step[other]["dev_nll"] = by_step[sel]["dev_nll"]           # a tie between the two evaluations
    by_step[other]["dev_bacc"] = by_step[sel]["dev_bacc"]
    pp.write_text(json.dumps(piece), encoding="utf-8")
    code = RC.main(["--verify", "--seeds", "0"])
    out = capsys.readouterr().out
    if sel == 20:                                                 # the earlier step was selected: still correct
        assert code == 0 and "PASS" in out
    else:                                                         # the later step was selected: ties go to the earlier one
        assert code == 1 and "selected_step 40 != argmin 20" in out


def test_verify_fails_for_missing_seed(tiny_runs, monkeypatch, capsys):
    tiny_env(monkeypatch, tiny_runs["res"], tiny_runs["ref"])
    assert RC.main(["--verify", "--seeds", "2"]) == 1
    assert "missing" in capsys.readouterr().out


# ----------------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------------
def test_merge_requires_all_seeds_verifies_first_and_never_overwrites(tiny_runs, monkeypatch, capsys, tmp_path):
    res2 = tmp_path / "results"
    shutil.copytree(tiny_runs["res"], res2)
    tiny_env(monkeypatch, res2, tiny_runs["ref"])
    with pytest.raises(SystemExit, match="needs all 20 seeds"):                # the real seed set is 0..19
        RC.main(["--merge", "--seeds", "0", "1"])
    monkeypatch.setattr(RC, "ALL_SEEDS", [0, 1])
    # a tampered seed blocks the merge, nothing is written
    dump = res2 / "instances" / "cc_q12_ctl4_seed1.npz"
    good = dict(np.load(dump))
    s = good["scales"].copy()
    s[1, 1] = 0.9
    _rewrite_npz(dump, scales=s)
    before = _tree(res2)
    with pytest.raises(SystemExit, match=r"verification failed for seeds \[1\]"):
        RC.main(["--merge"])
    assert _tree(res2) == before
    _rewrite_npz(dump, scales=good["scales"])
    # a lock blocks it as well
    (res2 / "_pieces" / "cc_q12_ctl4_seed1.lock").write_text("pid 1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="still claimed"):
        RC.main(["--merge"])
    (res2 / "_pieces" / "cc_q12_ctl4_seed1.lock").unlink()
    capsys.readouterr()
    assert RC.main(["--merge"]) == 0
    m = json.loads((res2 / "cc_q12_ctl4.json").read_text(encoding="utf-8"))
    ref = json.loads(REF_MERGED.read_text(encoding="utf-8"))
    assert set(m) == set(ref), sorted(set(m) ^ set(ref))                   # the top-level layout of cc_q12_ts.json
    assert m["complete"] is True and m["seeds"] == [0, 1] and [r["seed"] for r in m["runs"]] == [0, 1]
    assert m["n_layers"] == 4 and m["steps"] == TINY_STEPS and m["n_qubits"] == 12 and m["train_scales"] is False
    assert m["torch_threads"] == [4] and m["torch_threads_by_seed"] == {"0": 4, "1": 4}
    assert m["readout"] == "wire0" and m["select"] == "nll" and m["schema_version"] == "tscale-v1"
    assert set(m["sha256"]) == {"0", "1"} and set(m["runs"][0]) == set(ref["runs"][0])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        RC.main(["--merge"])


# ----------------------------------------------------------------------------------
# guards
# ----------------------------------------------------------------------------------
@pytest.mark.parametrize("args,needle", [
    (["--seeds", "20"], "outside 0..19"),
    (["--seeds", "39"], "outside 0..19"),
    (["--seeds", "100"], "outside 0..19"),
    (["--seeds", "-1"], "outside 0..19"),
    (["--seeds", "3", "3"], "duplicate"),
    ([], "explicit --seeds"),
    (["--verify", "--seeds", "20"], "outside 0..19"),
    (["--merge", "--seeds", "25"], "outside 0..19"),
])
def test_seed_guard_refuses_before_anything_is_written(monkeypatch, tmp_path, args, needle):
    tiny_env(monkeypatch, tmp_path / "results", write_reference(tmp_path / "ref_results", [0, 3]))
    before = _tree(tmp_path / "results")
    with pytest.raises(SystemExit) as e:
        RC.main(args)
    assert needle in str(e.value)
    assert _tree(tmp_path / "results") == before


@pytest.mark.parametrize("opt", [["--tag", "q12_ts"], ["--threads", "1"], ["--layers", "3"], ["--steps", "440"],
                                 ["--qubits", "8"], ["--dataset", "sb"], ["--readout", "parity"]])
def test_nothing_but_the_seeds_can_be_chosen_on_the_command_line(opt):
    with pytest.raises(SystemExit) as e:
        RC.main(["--seeds", "0", *opt])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        RC.main(["--merge", "--verify"])
    assert e.value.code == 2


@pytest.mark.parametrize("what", ["dump", "piece", "lock", "partial", "merged"])
def test_output_guard_refuses_existing_files_and_leaves_no_lock(tiny_runs, monkeypatch, tmp_path, what):
    res2 = tmp_path / "results"
    tiny_env(monkeypatch, res2, tiny_runs["ref"])
    path = {"dump": RT.dump_path("q12_ctl4", 3), "piece": RT.piece_path("q12_ctl4", 3),
            "lock": RT.lock_path("q12_ctl4", 3), "partial": RT.partial_path("q12_ctl4", 3),
            "merged": RT.merged_path("q12_ctl4")}[what]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"SENTINEL")
    before = _tree(res2)
    with pytest.raises(SystemExit) as e:
        RC.main(["--seeds", "2", "3"])
    assert "already exists" in str(e.value)
    assert _tree(res2) == before and path.read_bytes() == b"SENTINEL"


def test_train_refuses_the_output_of_an_earlier_run(tiny_runs, monkeypatch, tmp_path):
    res2 = tmp_path / "results"
    shutil.copytree(tiny_runs["res"], res2)
    tiny_env(monkeypatch, res2, tiny_runs["ref"])
    before = _tree(res2)
    with pytest.raises(SystemExit, match="already exists"):
        RC.main(["--seeds", "0"])
    assert _tree(res2) == before


def test_second_process_claiming_a_running_seed_is_refused(monkeypatch, tmp_path):
    ref = write_reference(tmp_path / "ref_results", [0, 3])
    res = tmp_path / "results"
    tiny_env(monkeypatch, res, ref)
    other = RT.lock_path("q12_ctl4", 3)
    RT._claim(other)                                              # as a running process of seed 3 would
    assert other.exists()
    with pytest.raises(SystemExit, match="already exists"):
        RC.main(["--seeds", "0", "3"])
    assert _tree(res) == {"_pieces", "_pieces/cc_q12_ctl4_seed3.lock"}
    # the race itself: the exclusive create fails for the second claimant and its own locks are released
    real_claim, n = RT._claim, []

    def racing_claim(path):
        n.append(path)
        if len(n) == 2:
            raise FileExistsError(str(path))
        return real_claim(path)

    other.unlink()
    monkeypatch.setattr(RT, "_claim", racing_claim)
    with pytest.raises(SystemExit, match="another process claimed"):
        RC.main(["--seeds", "0", "3"])
    assert _tree(res) == {"_pieces"}


def test_preflight_stops_before_any_training_when_the_reference_labels_differ(monkeypatch, tmp_path):
    ref = write_reference(tmp_path / "ref_results", [0, 3], flip_label_of=3)
    res = tmp_path / "results"
    tiny_env(monkeypatch, res, ref)
    monkeypatch.setattr(T, "train_vqc_tscale", lambda *a, **k: pytest.fail("training must not start"))
    with pytest.raises(SystemExit, match="STOP: split of q12_ctl4 seed 3 differs from the plan.*y_test differs"):
        RC.main(["--seeds", "0", "3"])                            # seed 0 is fine, seed 3 stops the whole call
    assert _tree(res) == {"_pieces"}                              # no dump, no piece, no lock left behind


@pytest.mark.parametrize("bad", ["sizes", "n_components", "evr", "shape"])
def test_check_split_stops_on_every_plan_deviation(monkeypatch, tmp_path, bad):
    ref = write_reference(tmp_path / "ref_results", [0])
    tiny_env(monkeypatch, tmp_path / "results", ref)
    sp = synth_split(0)
    RC.check_split(sp, 0)                                         # the unmodified split passes
    if bad == "sizes":
        sp.meta["sizes"] = {**sp.meta["sizes"], "cal": 41}
    elif bad == "n_components":
        sp.meta["n_components"] = 8
    elif bad == "evr":
        sp.meta["evr"] += 1e-9
    else:
        sp.x_dev = sp.x_dev[:, :8]
    with pytest.raises(SystemExit, match="differs from the plan"):
        RC.check_split(sp, 0)
