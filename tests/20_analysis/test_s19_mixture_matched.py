# -*- coding: utf-8 -*-
"""Tests for scripts/20_analysis/cc_s19_mixture_matched.py (S19, plan v13b sections 3 and 6, R4 to R6).

  * variant data: `orig` keeps the dump's labels, `relabel` redraws them with `cc_e2r_perseed.redraw_labels`; alpha is
    0.8 x the error rate of the MIXED dev probabilities on the variant's dev labels
  * cell summary on hand-built rows: positive counts, certified-ladder / empty-pool counts (and the difference to
    `summarise` counts.none, which also counts uncertified seeds), interval classes, t interval against scipy
  * synthetic end to end (inline, one worker): stored e2r inputs produced by the project's own functions, S17's three
    checks plus the R5 check pass, per-seed values equal a direct recomputation with E2 functions, the summary equals
    `cc_s11_fine_fixed.summarise` of the stored rows, output once and refusal to overwrite, --checks-only writes nothing
  * the R5 check sees the labels of `relabel` (a changed label stream aborts), tampered stored inputs abort without output
  * the worker pool gives the same numbers as inline; importing the script changes no frozen file
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "20_analysis"
sys.path.insert(0, str(SCRIPTS))

import cc_e2_heterogeneity as E2  # noqa: E402
import cc_e2r_perseed as E2R  # noqa: E402
import cc_s11_fine_fixed as S11  # noqa: E402
import cc_s17_frontier_gap as S17  # noqa: E402
import cc_s19_mixture_matched as S19  # noqa: E402

SEEDS_T = [0, 1]
H_T = [0.0, 1.0]
TAG = "sb_ts"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------- variant data
def _dump(path: Path, s: int, n=(200, 500, 150)):
    rng = np.random.default_rng(900 + s)
    arrays = {"seed": np.array(s)}
    for name, m in zip(("dev", "cal", "test"), n):
        q = rng.beta(0.3, 0.3, m).clip(1e-6, 1 - 1e-6)
        arrays[f"p_exact_{name}"] = np.stack([1 - q, q], 1)
        arrays[f"y_{name}"] = (rng.random(m) < q).astype(np.int8)
    np.savez(path, **arrays)


def test_variant_data_labels_and_alpha(tmp_path):
    f = tmp_path / "cc_sb_ts_seed0.npz"
    _dump(f, 0)
    d = np.load(f)
    mix = S17.rebuild_mixture(d, 0.5, 0)
    yd, yc, yt, alpha = S19.variant_data(d, mix, 0, "orig")
    assert np.array_equal(yd, d["y_dev"].astype(int)) and np.array_equal(yt, d["y_test"].astype(int))
    assert alpha == 0.8 * float((mix["dev"][0].argmax(1) != yd).mean())
    yd2, yc2, yt2, alpha2 = S19.variant_data(d, mix, 0, "relabel")
    assert np.array_equal(yd2, E2R.redraw_labels(mix["dev"][0], 0, 0))
    assert np.array_equal(yc2, E2R.redraw_labels(mix["cal"][0], 0, 1))
    assert np.array_equal(yt2, E2R.redraw_labels(mix["test"][0], 0, 2))
    assert alpha2 == 0.8 * float((mix["dev"][0].argmax(1) != yd2).mean())
    assert not np.array_equal(yc2, d["y_cal"].astype(int))


# ----------------------------------------------------------------------------------- cell summary on hand rows
def _fixed(cert, cov=0.5):
    return {"certified": cert, **({"test_cov": cov} if cert else {})}


def _row(seed, lad_cert, g_by_def, comp_by_def, cs=300.0, ts=310.0):
    lad = {"certified": lad_cert}
    if lad_cert:
        lad.update({"test_cov": 0.8, "test_shots": ts})
    gains = {name: {"g": g_by_def[name], "pool": [64], "comparator": comp_by_def[name], "comparator_cov": 0.5,
                    "comparator_over_ladder_test_shots": None} for name in S11.DEFS}
    return {"seed": seed, "alpha": 0.1, "fixed5": {}, "ladder": lad, "g5": g_by_def["g_fine"],
            "fixed9": {str(M): _fixed(M <= 256) for M in S11.FINE_MS},
            "c_s_ladder_cal_shots": cs if lad_cert else None, "t_s_ladder_test_shots": ts if lad_cert else None,
            "M_star": int(cs) if lad_cert else None, "M_star_record": _fixed(True) if lad_cert else None,
            "gains": gains}


def test_cell_summary_counts_classes_and_interval():
    gs = [0.02, 0.03, 0.01, 0.05, 0.02, 0.04]
    rows = []
    for i, g in enumerate(gs):                                           # six certified ladders, one empty pool
        comp = None if i == 5 else 128
        rows.append(_row(i, True, {n: g for n in S11.DEFS}, {n: comp for n in S11.DEFS}))
    rows.append(_row(6, False, {n: -0.3 for n in S11.DEFS}, {n: None for n in S11.DEFS}))     # uncertified, none certified
    rows.append(_row(7, False, {n: -0.2 for n in S11.DEFS}, {n: 128 for n in S11.DEFS}))      # uncertified, comparator
    c = S19.cell_summary(rows)
    all_g = np.array(gs + [-0.3, -0.2])
    gm = c["summary"]["gain"]["g_match"]
    assert gm["mean"] == pytest.approx(all_g.mean()) and c["n_seeds"] == 8
    lo, hi = stats.t.interval(0.95, 7, loc=all_g.mean(), scale=stats.sem(all_g))
    assert gm["ci95_t"][0] == pytest.approx(lo) and gm["ci95_t"][1] == pytest.approx(hi)
    assert c["n_positive"]["g_match"] == 6 and gm["n_positive"] == 6
    assert c["n_ladder_certified"] == 6 and c["n_ladder_not_certified"] == 2
    assert c["n_ladder_certified_no_comparator"] == {n: 1 for n in S11.DEFS}
    assert c["n_ladder_not_certified_no_fixed_certified"] == 1
    assert c["summarise_counts_none_includes_uncertified_seeds"] == {n: 2 for n in S11.DEFS}     # 1 + 1
    assert c["interval_class"]["g_match"] == "contains zero"
    # all positive and tight: above zero; all negative: below zero
    up = S19.cell_summary([_row(i, True, {n: 0.1 + 0.001 * i for n in S11.DEFS}, {n: 64 for n in S11.DEFS})
                           for i in range(5)])
    assert up["interval_class"]["g_match"] == "above zero" and up["n_ladder_certified_no_comparator"]["g_match"] == 0
    dn = S19.cell_summary([_row(i, True, {n: -0.1 - 0.001 * i for n in S11.DEFS}, {n: 64 for n in S11.DEFS})
                           for i in range(5)])
    assert dn["interval_class"]["g_match"] == "below zero"


# ----------------------------------------------------------------------------------- frozen files
def test_import_changes_no_frozen_file():
    before = {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED}
    assert before == S17.FROZEN_EXPECTED
    code = "import sys; sys.path.insert(0, %r); import cc_s19_mixture_matched" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(ROOT))
    assert {n: _sha(SCRIPTS / n) for n in S17.FROZEN_EXPECTED} == before


# ----------------------------------------------------------------------------------- synthetic end to end
@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """Stored inputs made by the project's own e2r functions on small synthetic dumps (tag sb_ts)."""
    rd = tmp_path_factory.mktemp("res")
    inst = rd / "instances"
    inst.mkdir()
    files = []
    for s in SEEDS_T:
        _dump(inst / f"cc_{TAG}_seed{s}.npz", s)
        files.append(str(inst / f"cc_{TAG}_seed{s}.npz"))
    per_seed, per_h, mix = {v: {} for v in S17.VARIANTS}, {v: {} for v in S17.VARIANTS}, []
    for h in H_T:
        rows, margins, mc, _lc = E2R.process_h(files, h, list(S17.VARIANTS), 0.3, 2.5, 0.8, lambda m: None)
        mix += mc
        for v in S17.VARIANTS:
            per_seed[v][str(h)] = rows[v]
            per_h[v][str(h)] = E2R.summarize_cell(rows[v], margins)
    cfg = {"tag": TAG, "variants": list(S17.VARIANTS), "t_easy": 0.3, "t_hard": 2.5, "h": H_T, "alpha_scale": 0.8,
           "fixed_Ms": E2.FIXED_MS, "seeds": SEEDS_T, "n_seeds": len(SEEDS_T)}
    (rd / f"cc_e2r_perseed_{TAG}.json").write_text(json.dumps(
        {"config": cfg, "per_h": per_h, "per_seed": per_seed, "mixture_checks": mix}), encoding="utf-8")
    (rd / f"cc_s7_cost_diagnostics_{TAG}.json").write_text(json.dumps(
        {"config": {"skipped_seeds_ladder_not_certified": []}, "per_seed": []}), encoding="utf-8")
    return rd


@pytest.fixture(autouse=True)
def small_plan(monkeypatch):
    monkeypatch.setattr(S17, "SEEDS", SEEDS_T)
    monkeypatch.setattr(S17, "H_GRID", H_T)


def _copy(stored, tmp_path):
    rd = tmp_path / "res"
    shutil.copytree(stored, rd)
    return rd


def _run(rd, od, *extra, workers="1"):
    return S19.main(["--tag", TAG, "--results-dir", str(rd), "--out-dir", str(od), "--workers", workers, *extra])


@pytest.fixture(scope="module")
def full_run(stored, tmp_path_factory):
    # module-scoped fixtures cannot use the function-scoped monkeypatch: patch by hand and restore
    old = (S17.SEEDS, S17.H_GRID)
    S17.SEEDS, S17.H_GRID = SEEDS_T, H_T
    try:
        od = tmp_path_factory.mktemp("out")
        out = _run(stored, od)
    finally:
        S17.SEEDS, S17.H_GRID = old
    return od, out


def test_checks_only_writes_nothing(stored, tmp_path):
    assert _run(stored, tmp_path / "out", "--checks-only") is None
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_end_to_end_regression_and_structure(full_run, stored):
    od, out = full_run
    p = od / f"cc_s19_mixture_matched_{TAG}.json"
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert set(blob) == {"config", "provenance", "regression", "per_h", "per_seed"}
    reg = blob["regression"]
    for k in ("a_share_equals_stored_mixture_checks", "b_mean_margin_equals_stored_old_aggregate",
              "c_ladder_replay_equals_stored_test_cov_and_test_shots", "g_mean_equals_stored_per_h_mean_g",
              "R5_five_budgets_ladder_alpha_g_equal_stored_e2r"):
        assert reg[k]["pass"] is True
    assert reg["R5_five_budgets_ladder_alpha_g_equal_stored_e2r"]["n_cells"] == 2 * len(H_T) * len(SEEDS_T)
    assert reg["frozen_files_sha256"]["all_equal_D21_before_and_after"] is True
    assert len(blob["provenance"]["dumps_sha256"]) == len(SEEDS_T)
    assert blob["provenance"]["modules"]["sha256"]["cc_s19_mixture_matched.py"] == _sha(SCRIPTS / "cc_s19_mixture_matched.py")
    assert blob["config"]["fixed_Ms_fine"] == [64, 96, 128, 192, 256, 384, 512, 768, 1024]
    st = json.loads((stored / f"cc_e2r_perseed_{TAG}.json").read_text(encoding="utf-8"))
    n_cert = 0
    for v in S17.VARIANTS:
        for h in H_T:
            rows = blob["per_seed"][v][str(h)]
            assert [r["seed"] for r in rows] == SEEDS_T
            for r_out, r_st in zip(rows, st["per_seed"][v][str(h)]):
                assert r_out["g5"] == r_st["g"] and r_out["ladder"] == r_st["ladder"] and r_out["alpha"] == r_st["alpha"]
                assert r_out["fixed5"] == r_st["fixed"]
                n_cert += int(r_out["ladder"]["certified"])
                # g_fine is A2's definition on the nine budgets
                g_ref = E2R.gain_from_records(r_out["fixed9"], r_out["ladder"])[0]
                assert r_out["gains"]["g_fine"]["g"] == g_ref
                # the gains are the S11 function of the stored records
                star = r_out["M_star_record"]
                again = S11.gains(r_out["ladder"], r_out["c_s_ladder_cal_shots"],
                                  {int(M): v_ for M, v_ in r_out["fixed9"].items()}, star, r_out["M_star"])
                assert again == r_out["gains"]
            cell = blob["per_h"][v][str(h)]
            assert cell["summary"] == S11.summarise(rows)
            gm = cell["summary"]["gain"]["g_match"]
            assert gm["mean"] == pytest.approx(float(np.mean([r["gains"]["g_match"]["g"] for r in rows])))
            assert cell["n_seeds"] == len(SEEDS_T)
            assert cell["n_ladder_certified"] == st["per_h"][v][str(h)]["n_ladder_certified"]
            assert cell["summary"]["gain"]["g5"]["mean"] == pytest.approx(st["per_h"][v][str(h)]["mean_g"], abs=1e-12)
    assert n_cert > 0                                   # the synthetic data certify some ladders


def test_fixed_family_values_equal_a_direct_recomputation(full_run, stored):
    """One extra budget (96) and the matched family, rebuilt with E2 functions only (fresh streams per family)."""
    od, _out = full_run
    blob = json.loads((od / f"cc_s19_mixture_matched_{TAG}.json").read_text(encoding="utf-8"))
    checked = 0
    for v in S17.VARIANTS:
        for h in H_T:
            for r in blob["per_seed"][v][str(h)]:
                s = r["seed"]
                d = np.load(stored / "instances" / f"cc_{TAG}_seed{s}.npz")
                mix = S17.rebuild_mixture(d, h, s)
                pc, pt = mix["cal"][0], mix["test"][0]
                _yd, yc, yt, alpha = S19.variant_data(d, mix, s, v)
                for M in ([96] + ([r["M_star"]] if r["M_star"] else [])):
                    kc = E2.fixed_sim(pc, M, np.random.default_rng(1000 + s))
                    b = E2.certify(lambda lam, dsh: E2.fixed_decide(kc, M, lam, dsh), yc, alpha)
                    rec = r["fixed9"]["96"] if M == 96 else r["M_star_record"]
                    assert rec["certified"] == (b is not None)
                    if b is not None:
                        kt = E2.fixed_sim(pt, M, np.random.default_rng(2000 + s))
                        ac, _pr = E2.fixed_decide(kt, M, b[1], b[2])
                        assert rec["test_cov"] == float(ac.mean()) and rec["lambda"] == float(b[1])
                        checked += 1
    assert checked > 0


def test_refusal_to_overwrite(full_run, stored):
    od, _out = full_run
    p = od / f"cc_s19_mixture_matched_{TAG}.json"
    b1 = p.read_bytes()
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        _run(stored, od)
    assert p.read_bytes() == b1


@pytest.mark.parametrize("what", ["share", "margin", "replay", "gmean", "fixed_record", "relabel_ladder", "g", "alpha"])
def test_tampered_stored_input_aborts_without_output(stored, tmp_path, what):
    rd = _copy(stored, tmp_path)
    pth = rd / f"cc_e2r_perseed_{TAG}.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    if what == "share":
        st["mixture_checks"][3]["share"] += 1e-9
    elif what == "margin":
        st["per_h"]["orig"]["1.0"]["old_aggregate"]["mean_margin"] += 1e-9
    elif what == "replay":
        rows = [r for h in H_T for r in st["per_seed"]["orig"][str(h)] if r["ladder"]["certified"]]
        rows[0]["ladder"]["test_cov"] += 1e-9
    elif what == "gmean":
        st["per_h"]["relabel"]["1.0"]["mean_g"] += 1e-9
    elif what == "fixed_record":
        rows = [r for h in H_T for r in st["per_seed"]["relabel"][str(h)] if r["fixed"]["64"]["certified"]]
        rows[0]["fixed"]["64"]["cal_accepted"] += 1
    elif what == "relabel_ladder":
        rows = [r for h in H_T for r in st["per_seed"]["relabel"][str(h)] if r["ladder"]["certified"]]
        rows[0]["ladder"]["test_risk"] += 1e-9
    elif what == "g":
        st["per_seed"]["relabel"]["0.0"][1]["g"] += 1e-9
    else:
        st["per_seed"]["relabel"]["1.0"][0]["alpha"] += 1e-9
    pth.write_text(json.dumps(st), encoding="utf-8")
    od = tmp_path / "out"
    with pytest.raises(SystemExit, match="REGRESSION FAILED"):
        _run(rd, od)
    assert not (od / f"cc_s19_mixture_matched_{TAG}.json").exists()


def test_r5_sees_the_label_stream_of_relabel(stored, tmp_path, monkeypatch):
    """S17's three checks do not see labels; a changed relabel stream must still be caught by the R5 check."""
    real = E2R.redraw_labels

    def other(p_new, seed, split):
        return real(p_new, seed + 1000, split)
    monkeypatch.setattr(E2R, "redraw_labels", other)
    with pytest.raises(SystemExit, match="REGRESSION FAILED.*five-budget"):
        _run(stored, tmp_path / "out")
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_frozen_hash_mismatch_refuses(stored, tmp_path, monkeypatch):
    bad = dict(S17.FROZEN_EXPECTED)
    bad["cc_risk_control.py"] = "0" * 64
    monkeypatch.setattr(S17, "FROZEN_EXPECTED", bad)
    with pytest.raises(SystemExit, match="REFUSED: a frozen file differs"):
        _run(stored, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_plan_configuration_mismatch_refuses(stored, tmp_path):
    rd = _copy(stored, tmp_path)
    pth = rd / f"cc_e2r_perseed_{TAG}.json"
    st = json.loads(pth.read_text(encoding="utf-8"))
    st["config"]["t_hard"] = 2.0
    pth.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED: stored e2r configuration"):
        _run(rd, tmp_path / "out")


def test_worker_pool_gives_the_same_numbers_as_inline(full_run, stored, tmp_path):
    _od, a = full_run
    b = _run(stored, tmp_path / "pool", workers="2")
    assert a["per_seed"] == b["per_seed"] and a["per_h"] == b["per_h"]
    assert b["config"]["workers"] == 2 and a["config"]["workers"] == 1
