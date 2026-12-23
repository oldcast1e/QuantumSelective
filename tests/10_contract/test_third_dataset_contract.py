# -*- coding: utf-8 -*-
"""Contract tests for the S24 third-dataset code (plan v14 sections 3.2, 3.3, 3.5 step 2).

Modules under test: scripts/10_experiments/cc_third_dataset.py, run_third_pilot.py, run_third_train.py.

Data use. No MAGIC or HTRU2 value is read: every test points cc_third_dataset.SOURCE_FILES / SOURCE_SHA256 at a SYNTHETIC
file written into pytest's tmp_path (same shape and class counts as the real file, or a tiny shape for the runner tests).
The real results/ folder is only read (the reference dump cc_sb_ts_seed0.npz for the key list and dtypes); every write goes
to tmp_path (C.RESULTS is monkeypatched and each test checks that nothing of the test tags appears in results/).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "10_experiments", ROOT / "scripts" / "20_analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cc_core as C                       # noqa: E402
import cc_tscale as T                     # noqa: E402
import cc_third_dataset as TD             # noqa: E402
import run_third_pilot as RP              # noqa: E402
import run_third_train as RT3             # noqa: E402
import run_spambase                       # noqa: E402

REAL_RESULTS = C.RESULTS
REF_DUMP = REAL_RESULTS / "instances" / "cc_sb_ts_seed0.npz"


@pytest.fixture(autouse=True)
def _restore_state():
    nq, thr, res = C.N_QUBITS, torch.get_num_threads(), C.RESULTS
    yield
    C.N_QUBITS = nq
    C.RESULTS = res
    torch.set_num_threads(thr)


def _real_test_files() -> list:
    return [p for pat in ("cc_tst3_*", "tst3_*", "mg_pilot_*", "ht_pilot_*", "cc_mg_*", "cc_ht_*")
            for p in REAL_RESULTS.rglob(pat)]


def _tree(p: Path) -> set:
    return {str(q.relative_to(p)).replace("\\", "/") for q in p.rglob("*")}


def _use_tmp_results(monkeypatch, base: Path) -> Path:
    res = base / "results"
    res.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(C, "RESULTS", res)
    assert C.RESULTS == res and REAL_RESULTS not in res.parents and res != REAL_RESULTS
    return res


def write_synthetic(path: Path, n_by_class: dict, n_features: int, seed: int, sort_by_class: bool = True,
                    line_end: str = "\n", shift: float = 0.8) -> Path:
    """Gaussian features with a class-dependent mean shift; class labels as given (str keys written verbatim)."""
    rng = np.random.default_rng(seed)
    labels = [k for k, n in n_by_class.items() for _ in range(n)]
    if not sort_by_class:
        rng.shuffle(labels)
    keys = list(n_by_class)
    mu = rng.normal(size=n_features)
    lines = []
    for lab in labels:
        x = rng.normal(size=n_features) * rng.uniform(0.5, 3.0, n_features) + shift * (keys.index(lab)) * mu
        lines.append(",".join(f"{v:.6f}" for v in x) + "," + str(lab))
    path.write_text(line_end.join(lines) + line_end, encoding="ascii", newline="")
    return path


def point_to(monkeypatch, key: str, path: Path) -> None:
    monkeypatch.setitem(TD.SOURCE_FILES, key, path)
    monkeypatch.setitem(TD.SOURCE_SHA256, key, TD.sha256_file(path))


@pytest.fixture(scope="module")
def synth_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic_sources")
    mg = write_synthetic(d / "magic_shape.data", {"g": 12332, "h": 6688}, 10, seed=11)
    ht = write_synthetic(d / "htru2_shape.csv", {"0": 16259, "1": 1639}, 8, seed=12, sort_by_class=False,
                         line_end="\r")
    return {"mg": mg, "ht": ht, "dir": d}


# ----------------------------------------------------------------------------------
# split builders
# ----------------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["mg", "ht"])
def test_split_sizes_meta_stratification_minority(monkeypatch, synth_files, key):
    point_to(monkeypatch, key, synth_files[key])
    spec = TD.DATASETS[key]
    sp = (TD.build_split_mg if key == "mg" else TD.build_split_ht)(3)
    assert sp.meta["sizes"] == spec["sizes"] and sp.meta["dataset"] == spec["name"] and sp.meta["seed"] == 3
    assert sp.meta["source_sha256"] == TD.SOURCE_SHA256[key] and sp.meta["source_file"] == str(synth_files[key])
    n_pos = spec["class_counts"][spec["positive"]]
    n_all = spec["n_rows"]
    tot = 0
    for part, name in (("tr", "train"), ("dev", "dev"), ("cal", "cal"), ("test", "test")):
        x, y = getattr(sp, f"x_{part}"), getattr(sp, f"y_{part}")
        assert x.shape == (spec["sizes"][name], 8) and y.dtype == np.int64 and set(np.unique(y)) <= {0, 1}
        assert abs(int(y.sum()) - spec["sizes"][name] * n_pos / n_all) <= 1.0     # stratified
        assert np.all(np.abs(x) <= np.pi)
        tot += int(y.sum())
    assert tot == n_pos                                           # 1 = the minority class, every row used once
    assert n_pos < n_all - n_pos
    # train fitting: each component's largest absolute TRAIN value maps to exactly pi
    assert np.array_equal(np.abs(sp.x_tr).max(axis=0), np.full(8, np.pi))


@pytest.mark.parametrize("key", ["mg", "ht"])
def test_split_deterministic_and_seed_dependent(monkeypatch, synth_files, key):
    point_to(monkeypatch, key, synth_files[key])
    a, b, c = TD.build_split(key, 5), TD.build_split(key, 5), TD.build_split(key, 6)
    for f in ("x_tr", "y_tr", "x_dev", "y_dev", "x_cal", "y_cal", "x_test", "y_test"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    assert not np.array_equal(a.x_tr, c.x_tr) and a.meta["evr"] == b.meta["evr"]


def test_split_fits_on_train_rows_only(monkeypatch, synth_files, tmp_path):
    """Changing every non-train row leaves the train features bit-identical and changes the others."""
    key, seed = "mg", 7
    point_to(monkeypatch, key, synth_files[key])
    sp0 = TD.build_split(key, seed)
    X, y, _ = TD.load_xy(key)
    from sklearn.model_selection import train_test_split
    sz = TD.DATASETS[key]["sizes"]
    idx = np.arange(len(y))
    i_rest, i_test, y_rest, _ = train_test_split(idx, y, test_size=sz["test"], random_state=seed, stratify=y)
    i_rest, i_cal, y_rest, _ = train_test_split(i_rest, y_rest, test_size=sz["cal"], random_state=seed, stratify=y_rest)
    i_tr, i_dev, _, _ = train_test_split(i_rest, y_rest, test_size=sz["dev"], random_state=seed, stratify=y_rest)
    lines = synth_files[key].read_text(encoding="ascii").splitlines()
    for i in np.r_[i_dev, i_cal, i_test]:
        vals = lines[i].split(",")
        lines[i] = ",".join(f"{float(v) * 1000.0 + 77.0:.6f}" for v in vals[:-1]) + "," + vals[-1]
    alt = tmp_path / "magic_shape_altered.data"
    alt.write_text("\n".join(lines) + "\n", encoding="ascii", newline="")
    point_to(monkeypatch, key, alt)
    sp1 = TD.build_split(key, seed)
    assert np.array_equal(sp0.x_tr, sp1.x_tr) and np.array_equal(sp0.y_tr, sp1.y_tr)
    assert sp0.meta["evr"] == sp1.meta["evr"]
    for f in ("x_dev", "x_cal", "x_test"):
        assert not np.array_equal(getattr(sp0, f), getattr(sp1, f)), f
    for f in ("y_dev", "y_cal", "y_test"):
        assert np.array_equal(getattr(sp0, f), getattr(sp1, f)), f


def test_split_equals_build_split_sb_pattern(monkeypatch, tmp_path):
    """On a Spambase-shaped synthetic file the new builder equals run_spambase.build_split_sb bit for bit."""
    f = write_synthetic(tmp_path / "spam_shape.data", {"0": 2788, "1": 1813}, 57, seed=21, sort_by_class=False)
    monkeypatch.setattr(run_spambase, "SB_CSV", f)
    monkeypatch.setitem(TD.DATASETS, "mg", {"name": "sb_shape_test", "uci_id": 0, "n_rows": 4601, "n_features": 57,
                                            "class_counts": {"0": 2788, "1": 1813}, "positive": "1",
                                            "sizes": {"train": 1601, "dev": 500, "cal": 1500, "test": 1000}})
    point_to(monkeypatch, "mg", f)
    for seed in (0, 13):
        a = run_spambase.build_split_sb(seed, 8)
        b = TD.build_split("mg", seed)
        for fld in ("x_tr", "y_tr", "x_dev", "y_dev", "x_cal", "y_cal", "x_test", "y_test"):
            assert np.array_equal(getattr(a, fld), getattr(b, fld)), (seed, fld)
        assert a.meta["evr"] == b.meta["evr"] and a.meta["sizes"] == b.meta["sizes"]


@pytest.mark.parametrize("bad", ["sha", "rows", "classes"])
def test_split_stops_on_unexpected_source(monkeypatch, synth_files, tmp_path, bad):
    key = "mg"
    if bad == "sha":
        monkeypatch.setitem(TD.SOURCE_FILES, key, synth_files[key])
        monkeypatch.setitem(TD.SOURCE_SHA256, key, "0" * 64)
    elif bad == "rows":
        point_to(monkeypatch, key, write_synthetic(tmp_path / "short.data", {"g": 12332, "h": 6687}, 10, seed=1))
    else:
        point_to(monkeypatch, key, write_synthetic(tmp_path / "cls.data", {"g": 12333, "h": 6687}, 10, seed=1))
    with pytest.raises(SystemExit) as e:
        TD.build_split(key, 0)
    assert "STOP" in str(e.value)


def test_registered_hashes_are_the_readme_values():
    assert TD.SOURCE_SHA256 == {"mg": "e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a",
                                "ht": "b13b4d8929e96ecd196e464c1c8a454c3ac2ffa631015f6388957531a9923f59"}
    assert str(TD.SOURCE_FILES["mg"]).endswith(str(Path("external") / "uci_159" / "magic04.data"))
    assert str(TD.SOURCE_FILES["ht"]).endswith(str(Path("external") / "uci_372" / "HTRU_2.csv"))
    assert sum(TD.DATASETS["mg"]["sizes"].values()) == 19020 and TD.DATASETS["mg"]["sizes"]["test"] == 7520
    assert sum(TD.DATASETS["ht"]["sizes"].values()) == 17898 and TD.DATASETS["ht"]["sizes"]["test"] == 6398


# ----------------------------------------------------------------------------------
# pilot runner
# ----------------------------------------------------------------------------------
def test_pilot_uses_train_and_dev_only_and_writes_only_its_file(monkeypatch, synth_files, tmp_path):
    point_to(monkeypatch, "mg", synth_files["mg"])
    res = _use_tmp_results(monkeypatch, tmp_path)
    monkeypatch.setitem(RP.FROZEN, "steps", 2)
    real_build = RP.build_split

    def poisoned(key, seed):
        sp = real_build(key, seed)
        sp.x_cal = np.full_like(sp.x_cal, np.nan)
        sp.x_test = np.full_like(sp.x_test, np.nan)
        sp.y_cal = np.full_like(sp.y_cal, -1)
        sp.y_test = np.full_like(sp.y_test, -1)
        return sp

    monkeypatch.setattr(RP, "build_split", poisoned)
    seen = {"train": [], "probs": []}
    real_train, real_probs = T.train_vqc_tscale, T.exact_probs_tscale

    def spy_train(split, *a, **k):
        seen["train"].append((split.x_cal, split.x_test, split.y_cal, split.y_test, len(split.y_tr), len(split.y_dev)))
        return real_train(split, *a, **k)

    def spy_probs(x, *a, **k):
        seen["probs"].append(np.asarray(x).shape)
        assert np.isfinite(np.asarray(x)).all()
        return real_probs(x, *a, **k)

    monkeypatch.setattr(T, "train_vqc_tscale", spy_train)
    monkeypatch.setattr(T, "exact_probs_tscale", spy_probs)
    assert RP.main(["--dataset", "mg", "--seeds", "100"]) == 0
    assert seen["train"] == [(None, None, None, None, 4000, 1500)]
    assert seen["probs"] == [(1500, 8)]                      # dev only
    assert _tree(res) == {"_pilot", "_pilot/mg_pilot_seed100.json"}
    rec = json.loads((res / "_pilot" / "mg_pilot_seed100.json").read_text(encoding="utf-8"))
    dev = rec["dev"]
    for k in ("accuracy", "majority_rate", "balanced_accuracy", "mean_margin", "share_margin_lt_0.2",
              "share_margin_ge_0.9", "nll"):
        assert np.isfinite(dev[k]), k
    assert dev["n_dev"] == 1500 and dev["majority_class"] == 0
    assert dev["n_majority"] == round(1500 * (1 - rec["split_meta_train_dev"]["pos_rate"]["dev"]))
    assert rec["selected_step"] == 2 and rec["config"]["steps"] == 2 and rec["torch_threads"] == 1
    assert isinstance(dev["criterion"]["holds"], bool)
    text = json.dumps(rec)
    assert "p_exact_cal" not in text and "p_exact_test" not in text and "test_acc" not in text
    assert set(rec["split_meta_train_dev"]["pos_rate"]) == {"train", "dev"}
    assert not _real_test_files()
    # refuses to overwrite, and refuses non-pilot seeds before writing
    with pytest.raises(SystemExit):
        RP.main(["--dataset", "mg", "--seeds", "100"])
    for bad in (["0"], ["102"], ["100", "100"]):
        with pytest.raises(SystemExit):
            RP.main(["--dataset", "mg", "--seeds", *bad])
    assert _tree(res) == {"_pilot", "_pilot/mg_pilot_seed100.json"}


def test_pilot_criterion_integer_arithmetic():
    n, n_major = 1500, 1000
    y = np.r_[np.zeros(n_major, int), np.ones(n - n_major, int)]
    for n_correct, want in ((1045, True), (1044, False)):
        p = np.zeros((n, 2))
        pred = y.copy()
        pred[: n - n_correct] = 1 - pred[: n - n_correct]
        p[np.arange(n), pred] = 0.9
        p[np.arange(n), 1 - pred] = 0.1
        rep = RP.dev_report(p, y)
        assert rep["n_correct"] == n_correct and rep["criterion"]["holds"] is want
        assert rep["share_margin_ge_0.9"] == 0.0 and abs(rep["mean_margin"] - 0.8) < 1e-12


# ----------------------------------------------------------------------------------
# training runner, end to end on a tiny synthetic dataset
# ----------------------------------------------------------------------------------
TINY = {"name": "magic_gamma_uci159", "uci_id": 159, "n_rows": 600, "n_features": 10,
        "class_counts": {"g": 390, "h": 210}, "positive": "h",
        "sizes": {"train": 200, "dev": 100, "cal": 150, "test": 150}}
TINY_STEPS = 3


def _tiny_env(monkeypatch, src: Path, res: Path):
    monkeypatch.setitem(TD.DATASETS, "mg", dict(TINY))
    point_to(monkeypatch, "mg", src)
    monkeypatch.setattr(C, "RESULTS", res)
    monkeypatch.setattr(RT3, "STEPS", TINY_STEPS)
    monkeypatch.setitem(RT3.TAGS, "tst3_ts", ("mg", True))
    monkeypatch.setitem(RT3.TAGS, "tst3_ctl", ("mg", False))


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("third_train_runs")
    src = write_synthetic(base / "tiny_magic.data", {"g": 390, "h": 210}, 10, seed=31)
    res = base / "results"
    res.mkdir()
    mp = pytest.MonkeyPatch()
    nq, thr = C.N_QUBITS, torch.get_num_threads()
    try:
        _tiny_env(mp, src, res)
        assert not _real_test_files()
        assert RT3.main(["--tag", "tst3_ts", "--seeds", "1"]) == 0
        assert RT3.main(["--tag", "tst3_ts", "--seeds", "0"]) == 0
        assert RT3.main(["--tag", "tst3_ctl", "--seeds", "0", "1"]) == 0
        assert not _real_test_files()
    finally:
        mp.undo()
        C.N_QUBITS = nq
        torch.set_num_threads(thr)
    return {"base": base, "src": src, "res": res}


def test_train_writes_dumps_with_reference_keys(tiny_runs):
    ref = np.load(REF_DUMP)
    ref_keys = set(ref.files)
    assert set(RT3.DUMP_DTYPES) == ref_keys
    for tag in ("tst3_ts", "tst3_ctl"):
        for sd in (0, 1):
            z = np.load(tiny_runs["res"] / "instances" / f"cc_{tag}_seed{sd}.npz")
            assert set(z.files) == ref_keys, sorted(set(z.files) ^ ref_keys)
            for k in ref_keys:
                assert z[k].dtype.kind == ref[k].dtype.kind and z[k].dtype.itemsize == ref[k].dtype.itemsize or \
                    z[k].dtype.kind == "U", (tag, k, z[k].dtype, ref[k].dtype)
                assert z[k].ndim == ref[k].ndim, k
            assert z["weights"].shape == (3, 8, 3) and z["scales"].shape == (3, 8)
            assert str(z["schema_version"]) == T.SCHEMA_VERSION and str(z["readout"]) == "wire0"
            assert len(z["y_cal"]) == 150 and len(z["y_test"]) == 150 and len(z["y_dev"]) == 100
            if tag == "tst3_ctl":
                assert np.all(z["scales"] == 1.0)
            else:
                assert not np.all(z["scales"] == 1.0)
            piece = json.loads((tiny_runs["res"] / "_pieces" / f"cc_{tag}_seed{sd}.json").read_text(encoding="utf-8"))
            assert piece["source_data"] == {"path": str(tiny_runs["src"]), "sha256": TD.sha256_file(tiny_runs["src"])}
            assert piece["dataset"] == "magic_gamma_uci159" and piece["dataset_key"] == "mg"
            assert piece["n_qubits"] == 8 and piece["train_info"]["torch_threads"] == 1
            assert piece["train_scales"] is (tag == "tst3_ts") and piece["steps"] == TINY_STEPS
            assert piece["provenance"]["data_sha256"] == TD.sha256_file(tiny_runs["src"])
    assert not (tiny_runs["res"] / "_pieces" / "cc_tst3_ts_seed0.lock").exists()


def test_verify_passes_and_merge_writes(tiny_runs, monkeypatch, capsys, tmp_path):
    _tiny_env(monkeypatch, tiny_runs["src"], tiny_runs["res"])
    assert RT3.main(["--verify", "--tag", "tst3_ts", "--seeds", "0", "1"]) == 0
    assert RT3.main(["--verify", "--tag", "tst3_ctl", "--seeds", "0", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count(" OK") == 4 and out.count("control") == 2 and out.strip().splitlines()[-1] == "PASS"
    # merge in a copy so the module fixture stays merge-free
    res2 = tmp_path / "results"
    shutil.copytree(tiny_runs["res"], res2)
    monkeypatch.setattr(C, "RESULTS", res2)
    assert RT3.main(["--merge", "--tag", "tst3_ts", "--seeds", "1", "0"]) == 0
    m = json.loads((res2 / "cc_tst3_ts.json").read_text(encoding="utf-8"))
    assert m["seeds"] == [0, 1] and [r["seed"] for r in m["runs"]] == [0, 1] and m["train_scales"] is True
    assert m["source_data"]["sha256"] == TD.sha256_file(tiny_runs["src"]) and m["torch_threads"] == [1]
    with pytest.raises(SystemExit):
        RT3.main(["--merge", "--tag", "tst3_ts", "--seeds", "0", "1"])          # never overwrites


def _rewrite_npz(path: Path, **changes):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d.update(changes)
    path.unlink()
    with open(path, "xb") as f:
        np.savez_compressed(f, **d)


@pytest.mark.parametrize("case,needle", [
    ("tamper_p_dev", "p_exact_dev diff"),
    ("control_scales_moved", "scales not all 1 for a control tag"),
    ("main_scales_reset", "scales all 1 for a main-model tag"),
    ("missing_key", "dump keys differ"),
    ("data_changed", "SHA-256"),
])
def test_verify_fails_on_tampering(tiny_runs, monkeypatch, capsys, tmp_path, case, needle):
    res2 = tmp_path / "results"
    shutil.copytree(tiny_runs["res"], res2)
    _tiny_env(monkeypatch, tiny_runs["src"], res2)
    tag = "tst3_ctl" if case == "control_scales_moved" else "tst3_ts"
    dump = res2 / "instances" / f"cc_{tag}_seed0.npz"
    z = dict(np.load(dump))
    if case == "tamper_p_dev":
        p = z["p_exact_dev"].copy()
        p[0] = p[0][::-1]
        _rewrite_npz(dump, p_exact_dev=p)
    elif case == "control_scales_moved":
        s = z["scales"].copy()
        s[0, 0] = 1.01
        _rewrite_npz(dump, scales=s)
    elif case == "main_scales_reset":
        _rewrite_npz(dump, scales=np.ones_like(z["scales"]))
    elif case == "missing_key":
        with np.load(dump) as zz:
            d = {k: zz[k] for k in zz.files if k != "p_svm_test"}
        dump.unlink()
        with open(dump, "xb") as f:
            np.savez_compressed(f, **d)
    else:
        alt = tmp_path / "changed.data"
        alt.write_bytes(tiny_runs["src"].read_bytes() + b"\n")
        monkeypatch.setitem(TD.SOURCE_FILES, "mg", alt)            # expected hash unchanged -> STOP
    assert RT3.main(["--verify", "--tag", tag, "--seeds", "0"]) == 1
    out = capsys.readouterr().out
    assert needle in out and out.strip().splitlines()[-1] == "FAIL", out


@pytest.mark.parametrize("args,needle", [
    (["--tag", "tst3_ts", "--seeds", "20"], "outside 0..19"),
    (["--tag", "tst3_ts", "--seeds", "100"], "outside 0..19"),
    (["--tag", "tst3_ts", "--seeds", "-1"], "outside 0..19"),
    (["--tag", "tst3_ts", "--seeds", "3", "3"], "duplicate"),
    (["--tag", "sb_ts", "--seeds", "0"], "is not one of"),
    (["--tag", "mg_tsx", "--seeds", "0"], "is not one of"),
    (["--merge", "--tag", "tst3_ts", "--seeds", "25"], "outside 0..19"),
])
def test_train_guards_refuse_before_writing(monkeypatch, tmp_path, tiny_runs, args, needle):
    res = tmp_path / "results"
    res.mkdir()
    _tiny_env(monkeypatch, tiny_runs["src"], res)
    with pytest.raises(SystemExit) as e:
        RT3.main(args)
    assert needle in str(e.value)
    assert _tree(res) == set()


def test_train_refuses_existing_output_and_changed_data(monkeypatch, tmp_path, tiny_runs):
    res2 = tmp_path / "results"
    shutil.copytree(tiny_runs["res"], res2)
    _tiny_env(monkeypatch, tiny_runs["src"], res2)
    before = _tree(res2)
    with pytest.raises(SystemExit) as e:
        RT3.main(["--tag", "tst3_ts", "--seeds", "0", "2"])
    assert "already exists" in str(e.value) and _tree(res2) == before
    res3 = tmp_path / "results3"
    res3.mkdir()
    _tiny_env(monkeypatch, tiny_runs["src"], res3)
    monkeypatch.setitem(TD.SOURCE_SHA256, "mg", "f" * 64)
    with pytest.raises(SystemExit) as e:
        RT3.main(["--tag", "tst3_ts", "--seeds", "2"])
    assert "STOP" in str(e.value) and _tree(res3) == set()                 # no lock left behind


def test_runner_constants_are_the_frozen_configuration():
    assert (RT3.N_QUBITS, RT3.N_LAYERS, RT3.STEPS, RT3.LR, RT3.BATCH, RT3.READOUT, RT3.THREADS) == \
        (8, 3, 440, 0.08, 1024, "wire0", 1)
    assert RT3.TAGS == {"mg_ts": ("mg", True), "mg_ctl": ("mg", False), "ht_ts": ("ht", True), "ht_ctl": ("ht", False)}
    assert RT3.DATASET_NAME["mg"] == TD.DATASETS["mg"]["name"] and RT3.DATASET_NAME["ht"] == TD.DATASETS["ht"]["name"]
    assert RP.FROZEN == {"n_qubits": 8, "n_layers": 3, "steps": 440, "lr": 0.08, "batch": 1024, "readout": "wire0",
                         "train_scales": True, "class_weight": None, "select": "nll", "threads": 1}
    import inspect
    sig = inspect.signature(T.train_vqc_tscale)
    assert sig.parameters["lr"].default == 0.08 and sig.parameters["batch"].default == 1024
    assert sig.parameters["steps"].default == 440 and sig.parameters["n_layers"].default == 3


def test_analysis_functions_read_the_new_dumps(tiny_runs):
    import cc_a1_fixed_sequence as A1
    import cc_a2_real_task_gain as A2
    for tag in ("tst3_ts", "tst3_ctl"):
        d = np.load(tiny_runs["res"] / "instances" / f"cc_{tag}_seed0.npz")
        a1 = A1.analyse_seed(d)
        assert a1["seed"] == 0 and set(a1["procedures"]) == {"primary", "bonferroni", "dev_order"}
        json.dumps(a1, default=float)
        a2 = A2.analyze_seed(d)
        assert a2["seed"] == 0 and np.isfinite(a2["g"])
