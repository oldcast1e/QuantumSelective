"""E5 external data: mirror UCI pendigits and record the checks its use as a test split rests on.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 8 ("독립 추가 자료(우선 권고)") and section
2.4 (`dataset_fingerprint`).

Why pendigits and not another class subset of the same images
-------------------------------------------------------------
The review (M7) objects that the study rests on one small 4-class task from one circuit family.
v02 section 8 records the audit's finding that taking a different label subset of the SAME
`load_digits` image pool increases task variety but does NOT give data independence, and therefore
marks a separate dataset as the preferred route.  `pendigits` (UCI "Pen-Based Recognition of
Handwritten Digits", 10992 rows, 10 classes) records 8 resampled pen positions on a tablet -- sensor
trajectory data, not image pixels -- in 16 integer coordinates, which PCA-8 reduces to the same
eight angles the circuit already consumes.  So the task and the modality change while the circuit
stays untouched.

What this script checks before the data may be used as a fixed evaluation split
------------------------------------------------------------------------------
  * the writer-separation claim is read verbatim out of `pendigits.names` and confirmed to be
    present there (the device `p1_e1_data.py` uses for optdigits, rather than a paraphrase);
  * no evaluation row's 16 integer coordinates coincide exactly with a fitting row's -- "different
    file" is not "disjoint instances";
  * repeated feature vectors inside each part are counted, because those would make the evaluation
    instances mutually dependent even with no cross-part overlap.
The class combination is the fixed pre-specified {3,5,8,9}: the same four digit identities as the
study's task, so only the data source and the modality move, and nothing was inspected to choose it.

Paths (CLAUDE.md: external source data goes to the D drive regardless of size)
-----------------------------------------------------------------------------
Injected, never hard-coded: environment variable `AIMLAB_DATA_ROOT`, default `D:/AIMLAB`; the data
lands in `<root>/archive/data/pendigits/raw/` and the C side keeps only this provenance record.

Usage (qja env):
  python scripts/10_experiments/p1_e5_data.py
  python scripts/10_experiments/p1_e5_data.py --no-download   # fail instead of fetching
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S              # noqa: E402  (read-only)
import p1_core_ext as X           # noqa: E402
import p1_e5_task_circuit as TC   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--classes", type=int, nargs=4, default=list(TC.TASKS["P1"]["classes"]))
    a = ap.parse_args()

    prep = TC.prepare_pendigits_pools(tuple(a.classes), download=not a.no_download)
    c, ov, u = prep["counts"], prep["overlap_check"], prep["uci_description"]
    print(f"mirror            : {prep['mirror']['dir']}")
    print(f"newly downloaded  : {prep['mirror']['newly_downloaded'] or 'none (already mirrored)'}")
    print(f"writer separation : {u['writer_separation_confirmed_in_primary_description']} "
          f"-- \"{u['writer_separation_sentence']}\"")
    print(f"pendigits.tra     : {c['n_tra_total']} rows, {c['n_fit_in_classes']} in classes "
          f"{prep['classes']}  {c['class_counts_fit']}")
    print(f"pendigits.tes     : {c['n_tes_total']} rows, {c['n_eval_in_classes']} in classes "
          f"{prep['classes']}")
    print(f"duplicate check   : {ov['n_eval_rows_matching_fit']} evaluation rows match a fitting "
          f"row; repeated vectors within fit={ov['within_fit_repeated_vectors']}, "
          f"within eval={ov['within_eval_repeated_vectors']}")
    print(f"removed           : {c['n_eval_removed_as_duplicate']}")
    print(f"evaluation n      : {c['n_eval_final']}  {c['class_counts_eval_final']}")
    print(f"usable as independent evaluation: {prep['usable_as_independent_evaluation']}")

    out = {
        "experiment": "p1_e5_external_data_check",
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 8 (독립 추가 자료)",
        "task": "P1", "task_note": TC.TASKS["P1"]["note"],
        "selection_provenance": TC.selection_provenance(["P1"]),
        "why_a_separate_dataset": (
            "v02 section 8 records the audit's finding that another label subset of the same "
            "load_digits image pool increases task variety but does not give data independence, so "
            "a separate dataset is the preferred route for M7."),
        "role_in_e5": (
            "pendigits.tra (writers 1-30) supplies train/dev/val under the study's frozen 50/25/25 "
            "rule; pendigits.tes (the other 14 writers) is the fixed evaluation split to which the "
            "dev-frozen operating point is applied exactly once."),
        "provenance": X.provenance_ext(
            split_protocol="3way_plus_external",
            rng_convention="no random numbers are drawn by this script",
            dataset_fingerprints=prep["fingerprints"]),
        **TC.pendigits_report_dict(prep),
    }
    print("wrote", S.dump(out, S.RESULTS / "p1_e5_external_data.json"))


if __name__ == "__main__":
    main()
