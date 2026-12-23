# -*- coding: utf-8 -*-
"""Contract tests (i)-(xi) of plan v10 section 3.5 for scripts/20_analysis/cc_s6_early_deferral.py.

(i)    E equals cc_a2_real_task_gain.analyze_seed(d)["ladder"] exactly, and the stored A2 file within 1e-12
       (real main-tag dumps, a sample of seeds; the script itself enforces this for every seed of every run,
       and a run whose E differs from the stored A2 file by more than 1e-12 aborts without output)
(ii)   same trajectory, all 84 configurations: acceptance sets C <= E <= O; common acceptances have the same
       stage and label
(iii)  per-input shots C <= E <= O
(iv)   four hand examples: first-stage acceptance, early deferral of E, deferral of C only, unresolved to 1024
(v)    overwrite refusal; output written through a temporary file
(vi)   the dynamic programme of note section 4 (module cc_ladder_dp, not imported by the S6 script) agrees with
       ladder_decide Monte Carlo within 4 standard errors; O spends exactly 1024 shots on every input it
       does not accept
(vii)  reduction: eta_def = delta_shot / 5 makes C identical to E
(viii) on the whole grid the level-0.2 interval lies inside the level-delta_shot/5 interval
(ix)   dump count / seed set different from the plan -> refused
(x)    two runs on the same input give byte-identical output
(xi)   confirmation tags are refused without --confirm (checked before any file is touched)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "20_analysis"))

import cc_a2_real_task_gain as A2  # noqa: E402
import cc_e2_heterogeneity as E2  # noqa: E402
import cc_ladder_dp as DP  # noqa: E402
import cc_s6_early_deferral as S6  # noqa: E402
from cc_risk_control import cp_bounds, margin_interval, STAGES, MMAX  # noqa: E402

RESULTS = ROOT / "results"
GRID = [(float(lam), float(dsh)) for dsh in E2.DSHOT_GRID for lam in E2.LAMBDA_GRID]


def _synthetic_traj(n=3000, seed=11):
    rng = np.random.default_rng(seed)
    p1 = 0.5 + 0.5 * rng.beta(1.25, 0.72, n) * rng.choice([-1, 1], n)
    return E2.ladder_sim(np.stack([1 - p1, p1], 1), np.random.default_rng(seed + 1))


def _one(counts):
    return [np.array([float(c)]) for c in counts]


# ----------------------------------------------------------------------------------- (i)
@pytest.mark.parametrize("tag,seeds", [("sb_ts", [0, 1, 2]), ("q12_ts", [0])])
def test_i_E_equals_analyze_seed_and_stored_a2(tag, seeds):
    stored_path = RESULTS / f"cc_a2_real_task_gain_{tag}.json"
    stored = {int(r["seed"]): r["ladder"] for r in json.loads(stored_path.read_text(encoding="utf-8"))["per_seed"]}
    for s in seeds:
        d = np.load(RESULTS / "instances" / f"cc_{tag}_seed{s}.npz")
        row = S6.analyse_seed(d)               # raises if E differs from analyze_seed(d)["ladder"]
        E = row["policies"]["E"]
        ref = A2.analyze_seed(d)["ladder"]
        assert {k: E[k] for k in S6.LADDER_KEYS if k in E} == ref
        st = stored[s]
        assert E["certified"] == st["certified"]
        for k in S6.LADDER_KEYS:
            if k in st and not isinstance(st[k], bool) and k != "cal_accepted":
                assert abs(float(E[k]) - float(st[k])) <= 1e-12
            elif k in st:
                assert E[k] == st[k]
        assert row["fixed"] == A2.analyze_seed(d)["fixed"]


# ----------------------------------------------------------------------------------- (ii), (iii)
def test_ii_iii_inclusion_and_shots_on_full_grid():
    traj = _synthetic_traj()
    for lam, dsh in GRID:
        ae, pe, se = S6.decide_E(traj, lam, dsh)
        ao, po, so = S6.decide_O(traj, lam, dsh)
        ac, pc, sc = S6.decide_C(traj, lam, dsh)
        assert not np.any(ac & ~ae) and not np.any(ae & ~ao)          # C <= E <= O
        for (a1, p1, s1), (a2, p2, s2) in (((ac, pc, sc), (ae, pe, se)), ((ae, pe, se), (ao, po, so))):
            both = a1 & a2
            assert np.array_equal(s1[both], s2[both]) and np.array_equal(p1[both], p2[both])
        assert np.all(sc <= se) and np.all(se <= so)                   # (iii)


# ----------------------------------------------------------------------------------- (iv)
def _upper_margin(k, M, eta):
    lo, hi = cp_bounds(np.array([float(k)]), M, eta)
    return float(margin_interval(lo, hi)[1][0])


def test_iv_hand_examples():
    dsh = 0.05
    # 1. first-stage acceptance: 64 of 64 class-1 shots, lambda 0.3 -> all three accept at 64
    tr = _one([64, 128, 256, 512, 1024])
    for rule in (S6.decide_E, S6.decide_O, S6.decide_C):
        a, p, s = rule(tr, 0.3, dsh)
        assert a[0] and p[0] == 1 and s[0] == 64
    # 2. early deferral of E: 32 of 64 at every stage, lambda 0.6 -> E and C defer at 64, O runs to 1024
    tr = _one([32, 64, 128, 256, 512])
    assert _upper_margin(32, 64, dsh / 5) < 0.6
    a, _, s = S6.decide_E(tr, 0.6, dsh)
    assert (not a[0]) and s[0] == 64
    a, _, s = S6.decide_C(tr, 0.6, dsh)
    assert (not a[0]) and s[0] == 64
    a, _, s = S6.decide_O(tr, 0.6, dsh)
    assert (not a[0]) and s[0] == 1024
    # 3. deferral of C only: lambda between the narrow and the wide upper margins at stage 1
    u_wide, u_narrow = _upper_margin(32, 64, dsh / 5), _upper_margin(32, 64, S6.ETA_DEF)
    lam = 0.5 * (u_wide + u_narrow)
    assert u_narrow < lam < u_wide
    a, _, s = S6.decide_C(tr, lam, dsh)
    assert (not a[0]) and s[0] == 64
    a, _, s = S6.decide_E(tr, lam, dsh)
    assert s[0] > 64                                                     # E continues past stage 1
    # 4. unresolved to 1024: k/M about 0.65 at lambda 0.3 (margin estimate on the threshold)
    tr = _one([42, 83, 166, 333, 666])
    for rule in (S6.decide_E, S6.decide_O, S6.decide_C):
        a, _, s = rule(tr, 0.3, dsh)
        assert (not a[0]) and s[0] == 1024


# ----------------------------------------------------------------------------------- (v), (ix), (x), (xi)
def _make_dumps(rd: Path, tag: str, seeds, n=(200, 400, 300)):
    inst = rd / "instances"
    inst.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for s in seeds:
        rng = np.random.default_rng(900 + s)
        arrays = {"seed": np.array(s)}
        for name, m in zip(("dev", "cal", "test"), n):
            p1 = 0.5 + 0.5 * rng.beta(1.6, 0.6, m) * rng.choice([-1, 1], m)
            y = (rng.random(m) < p1).astype(int)
            arrays[f"p_exact_{name}"] = np.stack([1 - p1, p1], 1)
            arrays[f"y_{name}"] = y
        np.savez(inst / f"cc_{tag}_seed{s}.npz", **arrays)
        per_seed.append(A2.analyze_seed(np.load(inst / f"cc_{tag}_seed{s}.npz")))
    (rd / f"cc_a2_real_task_gain_{tag}.json").write_text(json.dumps({"per_seed": per_seed}), encoding="utf-8")


def test_v_x_refusal_tempfile_and_byte_identical(tmp_path, monkeypatch):
    monkeypatch.setitem(S6.TAG_SEEDS, "sb_ts", [0, 1])
    rd = tmp_path / "res"
    _make_dumps(rd, "sb_ts", [0, 1])
    o1, o2 = tmp_path / "o1", tmp_path / "o2"
    o1.mkdir()
    o2.mkdir()
    # (v) the output is written to a temporary name and then renamed onto the final name
    writes, renames = [], []
    orig_write, orig_replace = Path.write_text, Path.replace

    def rec_write(self, *a, **k):
        writes.append(self.name)
        return orig_write(self, *a, **k)

    def rec_replace(self, target):
        renames.append((self.name, Path(target).name))
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "write_text", rec_write)
    monkeypatch.setattr(Path, "replace", rec_replace)
    S6.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(o1)])
    monkeypatch.setattr(Path, "write_text", orig_write)
    monkeypatch.setattr(Path, "replace", orig_replace)
    assert writes == ["cc_s6_early_deferral_sb_ts.json.tmp"]
    assert renames == [("cc_s6_early_deferral_sb_ts.json.tmp", "cc_s6_early_deferral_sb_ts.json")]
    assert not list(o1.glob("*.tmp"))
    # (x) a second run on the same input is byte-identical
    S6.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(o2)])
    b1 = (o1 / "cc_s6_early_deferral_sb_ts.json").read_bytes()
    assert b1 == (o2 / "cc_s6_early_deferral_sb_ts.json").read_bytes()
    # (v) an existing output is never overwritten
    with pytest.raises(SystemExit, match="REFUSED: output .* already exists"):
        S6.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(o1)])
    assert (o1 / "cc_s6_early_deferral_sb_ts.json").read_bytes() == b1
    # a re-run before the freeze goes to a new labelled name and leaves the first output in place
    S6.main(["--tag", "sb_ts", "--label", "rerun1", "--results-dir", str(rd), "--out-dir", str(o1)])
    assert (o1 / "cc_s6_early_deferral_sb_ts_rerun1.json").read_bytes() == b1
    assert (o1 / "cc_s6_early_deferral_sb_ts.json").read_bytes() == b1


def test_ix_seed_set_refusals(tmp_path, monkeypatch):
    rd = tmp_path / "res"
    _make_dumps(rd, "sb_ts", [0, 1])
    # a planned seed is missing
    monkeypatch.setitem(S6.TAG_SEEDS, "sb_ts", [0, 1, 2])
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        S6.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "oa")])
    # an unplanned extra dump is present
    monkeypatch.setitem(S6.TAG_SEEDS, "sb_ts", [0])
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        S6.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "ob")])
    assert not (tmp_path / "oa").exists() and not (tmp_path / "ob").exists()


def test_i_stored_a2_mismatch_aborts(tmp_path, monkeypatch):
    monkeypatch.setitem(S6.TAG_SEEDS, "sb_ts", [0, 1])
    rd = tmp_path / "res"
    _make_dumps(rd, "sb_ts", [0, 1])
    p = rd / "cc_a2_real_task_gain_sb_ts.json"
    st = json.loads(p.read_text(encoding="utf-8"))
    lad = next(r["ladder"] for r in st["per_seed"] if r["ladder"]["certified"])
    lad["test_shots"] += 1e-9
    p.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(SystemExit, match="E differs from"):
        S6.main(["--tag", "sb_ts", "--results-dir", str(rd), "--out-dir", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "cc_s6_early_deferral_sb_ts.json").exists()


def test_ix_default_seed_table():
    assert S6.TAG_SEEDS == {"sb_ts": list(range(20)), "q12_ts": list(range(20)),
                            "sb_ts_cf": list(range(20, 40)), "q12_ts_cf": list(range(20, 30))}


@pytest.mark.parametrize("tag", ["sb_ts_cf", "q12_ts_cf"])
def test_xi_confirm_guard(tag, tmp_path):
    # empty temporary folders only: no confirmation dump or result is opened
    with pytest.raises(SystemExit, match=f"REFUSED: {tag} is a confirmation tag"):
        S6.main(["--tag", tag, "--results-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    # with --confirm the guard is passed and the run stops at the (empty) seed set instead
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        S6.main(["--tag", tag, "--confirm", "--results-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    # main tags need no --confirm
    with pytest.raises(SystemExit, match="REFUSED: dump seeds"):
        S6.main(["--tag", tag[:-3], "--results-dir", str(tmp_path), "--out-dir", str(tmp_path)])


# ----------------------------------------------------------------------------------- (vi)
@pytest.mark.parametrize("lam,dsh", [(0.3, 0.05), (0.6, 0.01)])
def test_vi_dynamic_programme_and_O_shots(lam, dsh):
    rng = np.random.default_rng(5)
    p1 = 0.5 + 0.5 * rng.beta(1.25, 0.72, 300) * rng.choice([-1, 1], 300)
    a, na, nr = DP.ladder_exact(p1, lam, dsh)
    P = np.stack([1 - p1, p1], 1)
    cov, shots = [], []
    for r in range(200):
        tr = E2.ladder_sim(P, np.random.default_rng(3000 + r))
        ac, _, sh = E2.ladder_decide(tr, lam, dsh)
        cov.append(ac.mean())
        shots.append(sh.mean())
        ao, _, so = S6.decide_O(tr, lam, dsh)
        assert so[~ao].sum() == 1024.0 * (~ao).sum()
    cov, shots = np.array(cov), np.array(shots)
    assert abs(a.mean() - cov.mean()) <= 4 * cov.std(ddof=1) / math.sqrt(len(cov))
    assert abs((na + nr).mean() - shots.mean()) <= 4 * shots.std(ddof=1) / math.sqrt(len(shots))


# ----------------------------------------------------------------------------------- (vii), (viii)
def test_vii_reduction_to_E():
    traj = _synthetic_traj(n=2000, seed=21)
    for lam, dsh in GRID:
        ae, pe, se = S6.decide_E(traj, lam, dsh)
        ac, pc, sc = S6.decide_C(traj, lam, dsh, eta_def=dsh / len(STAGES))
        assert np.array_equal(ae, ac) and np.array_equal(pe, pc) and np.array_equal(se, sc)


def test_viii_interval_nesting_on_grid():
    for dsh in E2.DSHOT_GRID:
        for M in STAGES:
            k = np.arange(M + 1, dtype=float)
            lo_w, hi_w = cp_bounds(k, M, dsh / len(STAGES))
            lo_n, hi_n = cp_bounds(k, M, S6.ETA_DEF)
            assert np.all(lo_n >= lo_w) and np.all(hi_n <= hi_w)


def test_s6_does_not_import_s7_or_dp():
    src = (ROOT / "scripts" / "20_analysis" / "cc_s6_early_deferral.py").read_text(encoding="utf-8")
    assert "cc_s7_cost_diagnostics" not in src and "cc_ladder_dp" not in src
    assert MMAX == 1024
