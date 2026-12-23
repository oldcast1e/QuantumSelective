"""E0 self-test: contracts of `p1_core_ext.py` that must hold before any experiment is run.

No quantum execution, no training, a few seconds of CPU.  It checks the things that would
otherwise only fail silently much later:

  1. the row-number-carrying split twin lands on exactly the same instances as the frozen
     `sqa_core._three_way_indices` (max abs error 0), and the frozen functions are untouched;
  2. the new four-way loader is a separate code path with disjoint splits, and it is NOT equal to
     the three-way split (that is the whole reason it may not be written into the old function);
  3. the external-test loader keeps train/dev/val bit-identical to `sqa_core.build_split`;
  4. the instance schema accepts a well-formed record and rejects each malformed one;
  5. the gate table reproduces `sqa_core.risk_coverage` (thresholds, achieved coverage, risk);
  6. the full-resolution curve contains the ten-point grid and agrees on it;
  7. AURC / E-AURC behave on curves whose answer is known in advance;
  8. the paired bootstrap finds no difference where there is none and a difference where there is;
  9. the one-shot output guard and the append-only ledger do what section 2.2 says;
 10. `provenance_ext` really adds all nine keys of section 2.4.

Usage:  python scripts/10_experiments/p1_selftest.py
Writes: results/p1_selftest.json  (and nothing else under results/)
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402
import p1_core_ext as X       # noqa: E402

CHECKS: list[dict] = []


def check(name: str, ok: bool, detail=None):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail is not None else ""),
          flush=True)
    return ok


def raises(fn, *a, **kw) -> str | None:
    """Return the exception text, or None when the call unexpectedly succeeded.

    Catches BaseException on purpose: the one-shot guard raises SystemExit, which is what a CLI
    should do, and a test for it must still be able to observe that.
    """
    try:
        fn(*a, **kw)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:                              # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


# --------------------------------------------------------------------------------------
def t_split_identity():
    errs = [X.verify_three_way_identity(s)["max_abs_err_features"] for s in range(5)]
    check("three-way twin reproduces the frozen split (seeds 0-4)", max(errs) == 0.0,
          {"max_abs_err": max(errs)})
    src = (Path(__file__).resolve().parent / "sqa_core.py").read_text(encoding="utf-8")
    for fn in ("_three_way_indices", "build_split", "build_split_rawpixel"):
        check(f"sqa_core.{fn} still present and single-definition",
              src.count(f"def {fn}(") == 1)


def t_four_way():
    sp = X.build_split_four_way(0)
    ids = {k: set(v.tolist()) for k, v in sp.ids.items()}
    sizes = {k: len(v) for k, v in sp.ids.items()}
    check("four-way sizes sum to 719", sum(sizes.values()) == 719, sizes)
    pairs = [("train", "dev"), ("train", "val"), ("train", "test"),
             ("dev", "val"), ("dev", "test"), ("val", "test")]
    check("four-way splits are pairwise disjoint",
          all(not (ids[a] & ids[b]) for a, b in pairs))
    check("four-way angle range within [0, pi]",
          float(sp.x_test.min()) >= 0.0 and float(sp.x_test.max()) <= np.pi + 1e-12,
          {"min": float(sp.x_test.min()), "max": float(sp.x_test.max())})
    base = S.build_split(0)
    differs = (base.x_dev.shape != sp.x_dev.shape
               or float(np.abs(base.x_dev - sp.x_dev).max()) > 0)
    check("four-way is NOT the three-way split (so it had to be a separate function)", differs,
          {"three_way_n_dev": len(base.y_dev), "four_way_n_dev": sizes["dev"]})
    check("four-way split meta states its status is internal sensitivity analysis",
          "NOT an independent evaluation" in sp.meta["status"])


def t_external():
    # plumbing fixture only: the held-out digit classes {0,1,2,4} stand in for the external file so
    # that the loader can be exercised offline.  E1's real source is UCI optdigits.tra on D:.
    from sklearn.datasets import load_digits
    d = load_digits()
    keep = np.isin(d.target, (0, 1, 2, 4))
    ex_x = d.data[keep].astype(np.float64)[:120]
    ex_y = np.zeros(120, dtype=np.int64)
    ex_i = np.flatnonzero(keep)[:120]
    sp = X.build_split_external(0, ex_x, ex_y, "selftest.fixture_not_real_external",
                                external_index=ex_i)
    base = S.build_split(0)
    err = max(float(np.abs(base.x_tr - sp.x_tr).max()), float(np.abs(base.x_dev - sp.x_dev).max()),
              float(np.abs(base.x_val - sp.x_val).max()))
    check("external loader leaves train/dev/val bit-identical to build_split", err == 0.0,
          {"max_abs_err": err})
    check("re-fitted preprocessor matches build_split exactly",
          sp.meta["preproc_consistency_max_abs_err_vs_build_split"] == 0.0)
    check("external test ids carry their own source string",
          all(i.startswith("selftest.fixture_not_real_external#") for i in sp.ids["test"][:3]),
          sp.ids["test"][0])
    check("external test features are clipped into the training angle range",
          float(sp.x_test.min()) >= 0.0 and float(sp.x_test.max()) <= np.pi + 1e-12)
    check("protocol string is 3way_plus_external", sp.meta["split_protocol"] == "3way_plus_external")


def _toy_record(n=40, m=3, g=10, seed=7):
    rng = np.random.default_rng(seed)
    scores = rng.random((n, m))
    return dict(
        source_name=np.asarray("selftest.toy"),
        orig_index=np.arange(n, dtype=np.int32),
        instance_id=np.asarray([f"selftest.toy#{i}" for i in range(n)]),
        y_true=rng.integers(0, 4, n).astype(np.int8),
        y_pred=rng.integers(0, 4, n).astype(np.int8),
        correct=rng.random(n) > 0.3,
        correct_basis=np.asarray("counts@1024"),
        p_exact=rng.dirichlet(np.ones(4), n),
        signal_names=np.asarray([f"sig{i}" for i in range(m)]),
        signal_scores=scores,
        accept_mask=rng.random((n, m, g)) > 0.5,
        thresholds=rng.random((m, g)),
        achieved_coverage=rng.random((m, g)),
        op_point_names=np.asarray(list(X.OP_POINT_NAMES)),
        op_point_targets=np.asarray([0.3, 0.5, 0.57]),
    )


def t_schema(tmp: Path):
    rec = _toy_record()
    info = X.dump_instances(tmp / "ok.npz", **rec)
    back = X.load_instances(tmp / "ok.npz")
    check("instance round trip preserves scores exactly",
          float(np.abs(back["signal_scores"] - rec["signal_scores"]).max()) == 0.0,
          {"bytes": info["bytes"], "n": info["n"], "m": info["m"]})
    check("instance file records the schema version and the coverage grid",
          str(back["schema_version"]) == X.INSTANCE_SCHEMA_VERSION
          and list(back["coverage_grid"]) == list(S.COVERAGE_GRID))

    bad = dict(rec); bad.pop("accept_mask")
    check("missing required array is rejected",
          raises(X.dump_instances, tmp / "b1.npz", **bad) is not None,
          raises(X.dump_instances, tmp / "b1.npz", **bad))
    bad = dict(rec); bad["thresholds"] = np.zeros((2, 10))
    check("wrong-shape array is rejected",
          raises(X.dump_instances, tmp / "b2.npz", **bad) is not None)
    bad = dict(rec); bad["instance_id"] = np.asarray(["dup"] * len(rec["y_true"]))
    check("duplicate instance_id is rejected",
          raises(X.dump_instances, tmp / "b3.npz", **bad) is not None)
    bad = dict(rec); bad["correct_basis"] = np.asarray("whatever")
    check("unknown correct_basis is rejected",
          raises(X.dump_instances, tmp / "b4.npz", **bad) is not None)
    bad = dict(rec); bad["surprise"] = np.zeros(3)
    check("unknown extra array is rejected (schema must be extended first)",
          raises(X.dump_instances, tmp / "b5.npz", **bad) is not None)

    # merging a 13th signal by identifier
    rng = np.random.default_rng(11)
    dev_ids = np.asarray([f"dev#{i}" for i in range(30)])
    dev_scores = rng.random(30)
    shuffled = np.arange(len(rec["y_true"]))[::-1]
    merged = X.merge_signal_into_instances(
        tmp / "ok.npz", tmp / "merged.npz", "llm_review",
        dev_ids, dev_scores,
        rec["instance_id"][shuffled], rng.random(len(shuffled)))
    m2 = X.load_instances(tmp / "merged.npz")
    check("merged file has one more signal, joined on instance_id",
          m2["signal_names"].tolist()[-1] == "llm_review"
          and m2["signal_scores"].shape[1] == rec["signal_scores"].shape[1] + 1
          and m2["accept_mask"].shape[1] == rec["accept_mask"].shape[1] + 1,
          {"signals": m2["signal_names"].tolist(), "bytes": merged["bytes"]})
    check("merging the same signal twice is refused",
          raises(X.merge_signal_into_instances, tmp / "merged.npz", tmp / "m3.npz", "llm_review",
                 dev_ids, dev_scores, rec["instance_id"], rng.random(len(rec["y_true"])))
          is not None)


def t_gate_and_curves():
    rng = np.random.default_rng(3)
    n_dev, n_val = 180, 180
    dev = rng.random(n_dev)
    val = rng.random(n_val)
    correct = rng.random(n_val) > 0.25
    thr, acc, ach = X.gate_table(dev, val)
    rows = S.risk_coverage(dev, val, correct)
    t_ok = all((r["threshold"] is None and not np.isfinite(thr[j])) or
               r["threshold"] == thr[j] for j, r in enumerate(rows))
    c_ok = all(abs(r["val_coverage"] - ach[j]) == 0.0 for j, r in enumerate(rows))
    n_ok = all(r["n_selected"] == int(acc[:, j].sum()) for j, r in enumerate(rows))
    check("gate_table equals sqa_core.risk_coverage (threshold, coverage, count)",
          t_ok and c_ok and n_ok)

    stacked = X.stack_signal_arrays({"a": dev, "b": dev}, {"a": val, "b": val})
    check("stack_signal_arrays keeps the signal axis in the accept mask",
          stacked["accept_mask"].shape == (n_val, 2, len(S.COVERAGE_GRID))
          and bool((stacked["accept_mask"][:, 0, :] == acc).all()))

    full = X.risk_coverage_full(dev, val, correct)
    idx = {round(t, 10): i for i, t in enumerate(full["target_coverage"])}
    hits, agree = 0, True
    for r in rows:
        i = idx.get(round(r["target_coverage"], 10))
        if i is None:
            continue
        hits += 1
        agree &= (full["n_selected"][i] == r["n_selected"])
        if r["n_selected"]:
            agree &= abs(full["risk"][i] - (1 - r["selective_accuracy"])) < 1e-15
    check("full-resolution grid contains the 10-point grid and agrees there",
          hits == len(rows) and agree, {"n_points": len(full["coverage"]), "matched": hits})
    check("coverage is non-increasing as the target tightens",
          all(full["coverage"][i] <= full["coverage"][i + 1] + 1e-12
              for i in range(len(full["coverage"]) - 1)))


def t_aurc():
    # a curve with constant risk r integrates to r
    cov = np.linspace(0.1, 1.0, 10)
    check("AURC of a constant-risk curve is that constant",
          abs(X.aurc(cov, np.full(10, 0.2)) - 0.2) < 1e-12)
    # a perfectly ranked signal has E-AURC 0 at every coverage below the accuracy
    n, k = 100, 80
    correct = np.zeros(n, dtype=bool)
    correct[:k] = True
    nsel = np.arange(1, n + 1)
    c = nsel / n
    r = np.where(nsel <= k, 0.0, (nsel - k) / nsel)
    e = X.e_aurc(c, r, correct)
    check("E-AURC of the optimal ranking is 0", abs(e["e_aurc"]) < 1e-12, e)
    worse = X.e_aurc(c, np.minimum(r + 0.05, 1.0), correct)
    check("E-AURC is positive for a worse-than-optimal curve", worse["e_aurc"] > 0,
          {"e_aurc": worse["e_aurc"]})
    nan_curve = X.aurc_with_range([0.1, 0.2, 0.3], [0.1, float("nan"), 0.3])
    check("undefined points are dropped and the covered range is reported",
          nan_curve["n_points"] == 2 and nan_curve["coverage_max"] == 0.3, nan_curve)


def t_paired_bootstrap():
    rng = np.random.default_rng(5)
    n = 200
    correct = rng.random(n) > 0.3
    a = rng.random(n)
    same = X.auroc_ci_paired(a, a.copy(), correct, np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET),
                             n_boot=400)
    check("identical signals give delta 0 and an interval containing 0",
          same["delta"] == 0.0 and not same["ci_excludes_zero"],
          {"ci": [same["ci_low"], same["ci_high"]], "valid": same["n_boot_valid"]})
    strong = np.where(correct, rng.random(n) * 0.4 + 0.6, rng.random(n) * 0.4)
    diff = X.auroc_ci_paired(strong, a, correct,
                             np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET), n_boot=400)
    check("an informative signal beats noise with an interval excluding 0",
          diff["delta"] > 0 and diff["ci_excludes_zero"] and diff["direction"] == "a>b",
          {"delta": round(diff["delta"], 4), "ci": [round(diff["ci_low"], 4),
                                                    round(diff["ci_high"], 4)]})
    check("the interval records its inference target and the reference width separately",
          "conditional on the trained model" in diff["inference_target"]
          and diff["reference_width_delta"] == X.DELTA_REFERENCE_AUROC
          and "exceeds_reference_width" in diff)
    allc = np.ones(n, dtype=bool)
    degen = X.auroc_ci_paired(a, strong, allc,
                             np.random.default_rng(X.BOOTSTRAP_STREAM_OFFSET), n_boot=50)
    check("degenerate resamples are counted, not silently redrawn",
          degen["n_boot_valid"] == 0, {"n_boot_valid": degen["n_boot_valid"]})


def t_guard_and_ledger(tmp: Path):
    p = tmp / "once.json"
    g1 = X.guard_output(p, force=False)
    check("first write is allowed with rerun_count 1", g1["rerun_count"] == 1)
    p.write_text('{"v": 1}', encoding="utf-8")
    check("second write without --force is refused",
          raises(X.guard_output, p, force=False) is not None)
    g2 = X.guard_output(p, force=True, reason="selftest")
    kept = tmp / "once.run1.json"
    check("--force preserves the previous artifact instead of overwriting",
          kept.exists() and json.loads(kept.read_text())["v"] == 1
          and g2["rerun_count"] == 2 and g2["previous_sha256"],
          {"preserved_as": g2["preserved_as"]})
    led = tmp / "ledger.jsonl"
    X.ledger_append({"a": 1}, path=led)
    X.ledger_append({"a": 2}, path=led)
    rows = [json.loads(l) for l in led.read_text(encoding="utf-8").splitlines()]
    check("ledger is append-only and timestamped",
          len(rows) == 2 and rows[0]["a"] == 1 and "timestamp_utc" in rows[0])


def t_provenance():
    prov = X.provenance_ext("3way_50_25_25", rerun_count=3)
    added = ["code_hashes", "sqa_core_sha256", "prereg_sha256", "release_bundle", "model_state",
             "dataset_fingerprint", "rng_convention", "split_protocol", "rerun_count"]
    check("all nine additive provenance keys are present",
          all(k in prov for k in added), {"n_keys": len(prov)})
    check("the twelve original provenance keys survive unchanged",
          all(k in prov for k in S.provenance()))
    check("an unknown split protocol is refused",
          raises(X.provenance_ext, "whatever") is not None)
    check("sqa_core hash is a real file hash",
          prov["sqa_core_sha256"] == X.sha256_file(
              Path(__file__).resolve().parent / "sqa_core.py"))
    a = X.agg([1.0, 2.0, float("nan")])
    check("agg excludes NaN and counts it", a["n"] == 2 and a["n_nan"] == 1 and a["mean"] == 1.5, a)
    fp = X.dataset_fingerprint("selftest", np.arange(12).reshape(4, 3), np.array([0, 1, 1, 2]))
    check("dataset fingerprint carries n, d, label distribution and array hash",
          fp["n"] == 4 and fp["d"] == 3 and fp["label_distribution"]["1"] == 2
          and len(fp["sha256_of_data_array"]) == 64)


def main():
    t0 = time.time()
    print("p1 self-test")
    with tempfile.TemporaryDirectory(prefix="p1_selftest_") as td:
        tmp = Path(td)
        t_split_identity()
        t_four_way()
        t_external()
        t_schema(tmp)
        t_gate_and_curves()
        t_aurc()
        t_paired_bootstrap()
        t_guard_and_ledger(tmp)
        t_provenance()

    n_fail = sum(1 for c in CHECKS if not c["ok"])
    out = {"experiment": "p1_e0_selftest",
           "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md sections 2.2-2.7, 3",
           "provenance": X.provenance_ext("3way_50_25_25"),
           "n_checks": len(CHECKS), "n_failed": n_fail,
           "all_passed": n_fail == 0,
           "checks": CHECKS,
           "wall_seconds": round(time.time() - t0, 1)}
    p = S.dump(out, S.RESULTS / "p1_selftest.json")
    print(f"\n{len(CHECKS) - n_fail}/{len(CHECKS)} checks passed in {out['wall_seconds']}s")
    print("wrote", p)
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
