"""E1 external data: the UCI optdigits training part as a fixed test split (option 3).

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 4 ("안 3. 외부 test 추가") and section 2.4
(`dataset_fingerprint`).

What this module is for
-----------------------
`sklearn.datasets.load_digits` ships the *test* part of UCI "Optical Recognition of Handwritten
Digits" (1797 rows).  The study's whole 719-instance pool of classes {3,5,8,9} is carved out of that
1797, so there is no unused instance left inside it.  The *training* part of the same UCI repository
(3823 rows) was never touched by this study, and the task is restricted to the same four classes.
This module downloads it, mirrors it to the D drive, and -- before anything is allowed to call it an
independent evaluation split -- checks the two conditions v02 section 4 recommendation 3 makes the
validity conditional on:

  * **non-use**: the rows are not part of `load_digits`;
  * **duplicate exclusion**: no 64-dimensional integer vector of the external part coincides exactly
    with one of `load_digits`.

The design document explicitly refuses to take the literature's word for either (v02 section 4,
"구현 시 64차원 벡터의 정확 일치 검사로 직접 확인"), so `duplicate_report()` does the comparison in
code and `prepare_external_test()` removes every match it finds and reports the count.  The writer
question is answered from the UCI original description, which is mirrored alongside the data and
quoted back in the report rather than paraphrased.

Paths (CLAUDE.md: external source data goes to the D drive regardless of size)
-----------------------------------------------------------------------------
The root is injected, never hard-coded: environment variable `AIMLAB_DATA_ROOT`, default
`D:/AIMLAB`.  Data lands in `<root>/archive/data/optdigits/raw/` and the C side keeps only the
provenance record this module writes (`<project>/results/p1_e1_external_data.json`).

Usage (qja env):
  python scripts/10_experiments/p1_e1_data.py                 # fetch if absent, check, report
  python scripts/10_experiments/p1_e1_data.py --no-download   # fail instead of fetching
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402  (read-only)
import p1_core_ext as X       # noqa: E402

# --------------------------------------------------------------------------------------
# where the external source data lives (injected, with a default -- never hard-coded)
# --------------------------------------------------------------------------------------
DATA_ROOT_ENV = "AIMLAB_DATA_ROOT"
DATA_ROOT_DEFAULT = "D:/AIMLAB"
OPTDIGITS_SUBDIR = "archive/data/optdigits"

UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits"
UCI_FILES = ("optdigits.tra", "optdigits.tes", "optdigits.names", "optdigits-orig.names")
UCI_ZIP = ("https://archive.ics.uci.edu/static/public/80/"
           "optical+recognition+of+handwritten+digits.zip")

SOURCE_TRA = "uci.optdigits.tra"
SOURCE_TES = "uci.optdigits.tes"

# UCI original description, section 4 of optdigits.names, quoted verbatim.  v02 section 4 required
# the writer question to be re-checked against the primary description and otherwise left unstated.
UCI_WRITER_SENTENCE = ("From a total of 43 people, 30 contributed to the training set and different "
                       "13 to the test set.")


def data_root() -> Path:
    return Path(os.environ.get(DATA_ROOT_ENV, DATA_ROOT_DEFAULT))


def optdigits_dir() -> Path:
    return data_root() / OPTDIGITS_SUBDIR / "raw"


# --------------------------------------------------------------------------------------
# acquisition and mirroring
# --------------------------------------------------------------------------------------
def ensure_optdigits(download: bool = True, include_zip: bool = True) -> dict:
    """Mirror the UCI files to the D drive if they are not already there; hash what is present."""
    d = optdigits_dir()
    d.mkdir(parents=True, exist_ok=True)
    wanted = [(f, f"{UCI_BASE}/{f}") for f in UCI_FILES]
    if include_zip:
        wanted.append((UCI_ZIP.rsplit("/", 1)[-1], UCI_ZIP))
    files, fetched = {}, []
    for name, url in wanted:
        p = d / name
        if not p.exists():
            if not download:
                raise SystemExit(f"missing external file {p} and --no-download was given; "
                                 f"fetch it from {url} and re-run")
            with urllib.request.urlopen(url, timeout=180) as r:   # noqa: S310 (fixed UCI host)
                p.write_bytes(r.read())
            fetched.append(name)
        files[name] = {"path": str(p), "sha256": X.sha256_file(p), "bytes": p.stat().st_size,
                       "url": url}
    return {"dir": str(d), "data_root": str(data_root()),
            "data_root_env": DATA_ROOT_ENV, "data_root_default": DATA_ROOT_DEFAULT,
            "files": files, "newly_downloaded": fetched,
            "mirror_rule": "CLAUDE.md: externally downloaded source data is mirrored to the D "
                           "drive regardless of size; the C side keeps provenance only"}


def read_optdigits(part: str = "tra") -> dict:
    """Parse one UCI csv part. Returns the raw 64 integer columns, the 0-9 label and the row index."""
    p = optdigits_dir() / f"optdigits.{part}"
    raw = np.loadtxt(p, delimiter=",", dtype=np.int64)
    return {"x_int": raw[:, :64].copy(), "y_raw": raw[:, 64].copy(),
            "row_index": np.arange(len(raw), dtype=np.int32),
            "source_name": f"uci.optdigits.{part}", "path": str(p), "n": int(len(raw))}


# --------------------------------------------------------------------------------------
# the two conditions that option 3's validity depends on (v02 section 4, recommendation 3)
# --------------------------------------------------------------------------------------
def _row_keys(a: np.ndarray) -> np.ndarray:
    """Exact-match keys for 64-dimensional integer vectors (byte view, so no float tolerance)."""
    b = np.ascontiguousarray(np.asarray(a, dtype=np.int64))
    return b.view([("", b.dtype)] * b.shape[1]).ravel()


def verify_load_digits_is_tes() -> dict:
    """Check the provenance claim that `load_digits` is the UCI *test* part, element by element.

    v02 section 4 rests option 3 on this: if `load_digits` were the training part instead, the
    external split would be the one the study has been using all along.  Compared as integers over
    all 1797 rows and all 64 columns, in file order.
    """
    from sklearn.datasets import load_digits
    sk = load_digits()
    tes = read_optdigits("tes")
    same_shape = bool(sk.data.shape == tes["x_int"].shape)
    out = {"sklearn_shape": list(sk.data.shape), "uci_tes_shape": list(tes["x_int"].shape),
           "same_shape": same_shape}
    if same_shape:
        out["max_abs_err_features"] = float(np.abs(sk.data.astype(np.int64)
                                                   - tes["x_int"]).max())
        out["labels_equal"] = bool((sk.target.astype(np.int64) == tes["y_raw"]).all())
        out["identical_in_file_order"] = bool(out["max_abs_err_features"] == 0.0
                                              and out["labels_equal"])
    else:
        out["identical_in_file_order"] = False
    out["criterion"] = "integer equality of all 64 columns and the label, in file order"
    return out


def duplicate_report(ext_x_int: np.ndarray, ext_y_raw: np.ndarray) -> dict:
    """Exact 64-dimensional integer duplicate check against `load_digits` (whole file and pool).

    Three questions are answered separately, because they carry different consequences:
      1. against all 1797 rows of `load_digits` -- the strictest reading of "unused data";
      2. against the 719 instances of classes {3,5,8,9} this study actually trained and evaluated on;
      3. inside the external part itself -- repeated feature vectors there would make the test
         instances mutually dependent even though none of them touches `load_digits`.
    Label agreement is reported for every match found, since a feature match under a different
    label would be a different problem from a plain duplicate.
    """
    from sklearn.datasets import load_digits
    sk = load_digits()
    sk_x = sk.data.astype(np.int64)
    sk_y = sk.target.astype(np.int64)
    pool = np.isin(sk_y, S.CLASS_LABELS)

    ext_k = _row_keys(ext_x_int)
    full_k = _row_keys(sk_x)
    pool_k = _row_keys(sk_x[pool])

    def against(ref_keys, ref_y, label):
        hit = np.isin(ext_k, ref_keys)
        idx = np.flatnonzero(hit)
        examples = []
        if len(idx):
            # resolve which reference rows each hit matched, to report label agreement
            lut = {}
            for j, k in enumerate(ref_keys.tolist()):
                lut.setdefault(k, []).append(j)
            for i in idx[:20].tolist():
                js = lut[ext_k[i]]
                examples.append({"external_row": int(i),
                                 "external_label": int(ext_y_raw[i]),
                                 "reference_rows": [int(j) for j in js],
                                 "reference_labels": [int(ref_y[j]) for j in js]})
        return {"reference": label, "n_reference_rows": int(len(ref_keys)),
                "n_external_rows": int(len(ext_k)), "n_matching_external_rows": int(len(idx)),
                "matching_external_rows": idx.tolist(),
                "match_examples": examples}

    within_vals, within_counts = np.unique(ext_k, return_counts=True)
    rep = within_vals[within_counts > 1]
    within = {"n_distinct_feature_vectors": int(len(within_vals)),
              "n_feature_vectors_appearing_more_than_once": int(len(rep)),
              "n_rows_in_repeated_groups": int(within_counts[within_counts > 1].sum()),
              "action": "reported only, not removed: these are distinct source instances and "
                        "removing them would change the external population"}

    a_full = against(full_k, sk_y, "sklearn.load_digits (all 1797 rows)")
    a_pool = against(pool_k, sk_y[pool], "sklearn.load_digits classes {3,5,8,9} (719 instances)")
    return {
        "criterion": "exact equality of the 64 integer pixel-block counts (byte-level row match, "
                     "no tolerance)",
        "against_load_digits_full": a_full,
        "against_study_pool_719": a_pool,
        "within_external": within,
        "removal_rule": "every external row matching ANY load_digits row is removed (the strictest "
                        "of the two checks), and the count is reported",
        "n_removed": a_full["n_matching_external_rows"],
        "independence_condition_met": bool(a_full["n_matching_external_rows"] == 0),
        "large_overlap_rule": "v02 section 4 recommendation 3: if the intersection turns out to be "
                              "large, option 3 is not used as an independent evaluation either",
    }


# --------------------------------------------------------------------------------------
def prepare_external_test(download: bool = True) -> dict:
    """The one entry point E1 calls: mirrored files, checks, and the cleaned external test arrays.

    Returns a dict whose `x_int` / `y` / `orig_index` are ready to be handed to
    `p1_core_ext.build_split_external`, together with every check result so the caller can refuse
    to proceed and can copy the numbers into its own result file.
    """
    mirror = ensure_optdigits(download=download)
    names_text = (optdigits_dir() / "optdigits.names").read_text(encoding="utf-8", errors="replace")
    tra = read_optdigits("tra")

    keep = np.isin(tra["y_raw"], S.CLASS_LABELS)
    x_cls = tra["x_int"][keep]
    y_cls = tra["y_raw"][keep]
    i_cls = tra["row_index"][keep]

    dup = duplicate_report(x_cls, y_cls)
    drop = np.zeros(len(x_cls), dtype=bool)
    drop[np.asarray(dup["against_load_digits_full"]["matching_external_rows"], dtype=int)] = True
    x_keep, y_keep, i_keep = x_cls[~drop], y_cls[~drop], i_cls[~drop]

    y_mapped = np.searchsorted(np.asarray(S.CLASS_LABELS), y_keep)
    vals, cnt = np.unique(y_keep, return_counts=True)

    out = {
        "source_name": SOURCE_TRA,
        "mirror": mirror,
        "uci_description": {
            "writer_separation_sentence": UCI_WRITER_SENTENCE,
            "writer_separation_confirmed_in_primary_description":
                UCI_WRITER_SENTENCE in " ".join(names_text.split()),
            "declared_n_tra": 3823, "declared_n_tes": 1797,
            "declared_class_counts_tra_3589": {"3": 389, "5": 376, "8": 380, "9": 382},
            "declared_class_counts_tes_3589": {"3": 183, "5": 182, "8": 174, "9": 180},
            "names_file_sha256": mirror["files"]["optdigits.names"]["sha256"],
        },
        "load_digits_is_uci_tes": verify_load_digits_is_tes(),
        "counts": {
            "n_tra_total": tra["n"],
            "n_tra_classes_3589": int(keep.sum()),
            "n_removed_as_duplicate": int(drop.sum()),
            "n_external_test_final": int(len(y_keep)),
            "class_counts_final": {str(int(v)): int(c) for v, c in zip(vals, cnt)},
        },
        "duplicate_check": dup,
        "x_int": x_keep, "y": y_mapped, "y_raw": y_keep, "orig_index": i_keep,
    }
    out["fingerprint"] = X.dataset_fingerprint(SOURCE_TRA, x_keep.astype(np.float64), y_mapped)
    out["usable_as_independent_evaluation"] = bool(
        dup["independence_condition_met"]
        and out["load_digits_is_uci_tes"]["identical_in_file_order"])
    return out


def report_dict(prep: dict) -> dict:
    """The JSON-serialisable part of `prepare_external_test` (arrays dropped)."""
    return {k: v for k, v in prep.items() if k not in ("x_int", "y", "y_raw", "orig_index")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true",
                    help="fail instead of fetching anything that is missing from the D mirror")
    a = ap.parse_args()

    prep = prepare_external_test(download=not a.no_download)
    rep = report_dict(prep)
    c, d = prep["counts"], prep["duplicate_check"]
    print(f"mirror            : {prep['mirror']['dir']}")
    print(f"newly downloaded  : {prep['mirror']['newly_downloaded'] or 'none (already mirrored)'}")
    print(f"load_digits == tes: {prep['load_digits_is_uci_tes']['identical_in_file_order']}")
    print(f"writer separation : "
          f"{prep['uci_description']['writer_separation_confirmed_in_primary_description']} "
          f"-- \"{UCI_WRITER_SENTENCE}\"")
    print(f"optdigits.tra     : {c['n_tra_total']} rows, {c['n_tra_classes_3589']} in classes "
          f"{list(S.CLASS_LABELS)}")
    print(f"duplicate check   : vs load_digits(1797) -> "
          f"{d['against_load_digits_full']['n_matching_external_rows']} matching rows; "
          f"vs the 719 pool -> {d['against_study_pool_719']['n_matching_external_rows']}")
    print(f"within external   : "
          f"{d['within_external']['n_feature_vectors_appearing_more_than_once']} feature vectors "
          f"repeated ({d['within_external']['n_rows_in_repeated_groups']} rows), reported only")
    print(f"removed           : {c['n_removed_as_duplicate']}")
    print(f"external test n   : {c['n_external_test_final']}  {c['class_counts_final']}")
    print(f"usable as independent evaluation: {prep['usable_as_independent_evaluation']}")

    out = {"experiment": "p1_e1_external_data_check",
           "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 4 (안 3)",
           "provenance": X.provenance_ext(
               split_protocol="3way_plus_external",
               rng_convention="no random numbers are drawn by this script",
               dataset_fingerprints={SOURCE_TRA: prep["fingerprint"]}),
           **rep}
    print("wrote", S.dump(out, S.RESULTS / "p1_e1_external_data.json"))


if __name__ == "__main__":
    main()
