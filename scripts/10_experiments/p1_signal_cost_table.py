"""Design v02 section 6, Table 9: a declared cost/provenance table for the 13 abstention signals.

Classification below was read directly from the signal-generating code (cited per row), not
inferred or estimated. Run once; no quantum execution, no new data. Writes
results/signal_cost_table.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ROWS = [
    dict(signal="margin", category="judgment_process",
         input_info_kind="shot-count aggregate (p_hat) of the shared per-instance record",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun="n/a (reads the summed aggregate, not a sub-run)",
         uses_dev_labels=False, training_steps=0, free_parameters=0,
         classical_compute_scale="O(1) sort of 4 class probabilities per instance",
         independence_or_resampling="deterministic function of the shared record; no resampling",
         source="sqa_core.py:294-303 (process_signals)"),
    dict(signal="confidence", category="judgment_process",
         input_info_kind="shot-count aggregate (p_hat) of the shared per-instance record",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun="n/a",
         uses_dev_labels=False, training_steps=0, free_parameters=0,
         classical_compute_scale="O(1) sort of 4 class probabilities per instance",
         independence_or_resampling="deterministic function of the shared record; no resampling",
         source="sqa_core.py:294-303"),
    dict(signal="neg_entropy", category="judgment_process",
         input_info_kind="shot-count aggregate (p_hat) of the shared per-instance record",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun="n/a",
         uses_dev_labels=False, training_steps=0, free_parameters=0,
         classical_compute_scale="O(1) entropy over 4 outcomes per instance",
         independence_or_resampling="deterministic function of the shared record; no resampling",
         source="sqa_core.py:294-303"),
    dict(signal="neg_var_Z", category="judgment_process",
         input_info_kind="shot-count aggregate (p_hat) of the shared per-instance record",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun="n/a",
         uses_dev_labels=False, training_steps=0, free_parameters=0,
         classical_compute_scale="O(1) two-qubit Z-expectation variance per instance",
         independence_or_resampling="deterministic function of the shared record; no resampling",
         source="sqa_core.py:294-303"),
    dict(signal="boot_stability", category="judgment_process",
         input_info_kind="shot counts of the shared per-instance record, resampled",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun="n/a (resamples the whole 1024-shot proportion, not a physical sub-run)",
         uses_dev_labels=False, training_steps=0, free_parameters=0,
         classical_compute_scale="O(n_boot=200) multinomial resamples per instance",
         independence_or_resampling="WITH replacement (bootstrap of the record's estimated proportion)",
         source="sqa_core.py:294-313"),
    dict(signal="repeat_consensus", category="post_hoc_meta",
         input_info_kind="4 physical sub-runs (chunks) of the shared per-instance record",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun=256,
         uses_dev_labels=False, training_steps=0, free_parameters=0,
         classical_compute_scale="O(4) vote count per instance",
         independence_or_resampling="WITHOUT replacement (fixed partition of the one record into 4 chunks, not resampled)",
         source="sqa_core.py:317-328; sample_shots n_chunks=4 default"),
    dict(signal="aux_input", category="post_hoc_learned",
         input_info_kind="instance features (8-dim PCA) only; does not read p_hat",
         extra_circuit_executions=0, total_shots_used=0, shots_per_subrun="n/a",
         uses_dev_labels=True, training_steps="n/a (closed-form logistic-regression fit, max_iter=4000 cap)",
         free_parameters="9 (8 feature weights + bias)",
         classical_compute_scale="2-fold out-of-fold logistic-regression fit on dev + one full-dev fit for val",
         independence_or_resampling="dev scores out-of-fold (never see their own label); val scores from a model fit on the whole dev split",
         source="run_core.py:36-67 (aux_predictor_signals)"),
    dict(signal="aux_input_probs", category="post_hoc_learned",
         input_info_kind="instance features (8-dim PCA) + the shared record's measured class distribution (p_hat, 4-dim)",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun="n/a",
         uses_dev_labels=True, training_steps="n/a (closed-form logistic-regression fit)",
         free_parameters="13 (8 feature + 4 probability weights + bias)",
         classical_compute_scale="2-fold out-of-fold logistic-regression fit on dev + one full-dev fit for val",
         independence_or_resampling="dev scores out-of-fold; val scores from a model fit on the whole dev split",
         source="run_core.py:36-67"),
    dict(signal="aux_sorted", category="post_hoc_learned",
         input_info_kind="instance features (8-dim PCA) + the shared record's class probabilities sorted descending (4-dim order statistics)",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun="n/a",
         uses_dev_labels=True, training_steps="n/a (closed-form logistic-regression fit)",
         free_parameters="13 (8 feature + 4 order-statistic weights + bias)",
         classical_compute_scale="2-fold out-of-fold logistic-regression fit on dev + one full-dev fit for val",
         independence_or_resampling="dev scores out-of-fold; val scores from a model fit on the whole dev split",
         source="run_core.py:36-67"),
    dict(signal="meta_vqc", category="post_hoc_learned",
         input_info_kind="instance features (8-dim PCA) only; does not read p_hat; trains a second, independently initialised circuit",
         extra_circuit_executions="yes -- a full second parameterised quantum circuit, trained from scratch per seed (160 optimizer steps, forward+backward each step, plus one final exact-probability forward pass)",
         total_shots_used="0 (training and final read-out use exact simulated probabilities, not sampled shots)",
         shots_per_subrun="n/a",
         uses_dev_labels=True, training_steps=160,
         free_parameters="same ansatz shape as the primary circuit (S.weight_shape(n_layers)), freshly initialised, not shared with it",
         classical_compute_scale="160 Adam steps over the full dev-train batch, differentiating through the quantum simulator each step",
         independence_or_resampling="trained once per seed; not resampled",
         source="run_core.py:78-104 (_train_meta_vqc_once, meta_vqc_signals)"),
    dict(signal="ood_centroid_min_dist", category="feature_typicality",
         input_info_kind="instance features (8-dim PCA) + train-split class centroids; does not read p_hat",
         extra_circuit_executions=0, total_shots_used=0, shots_per_subrun="n/a",
         uses_dev_labels=False, training_steps=0, free_parameters=0,
         classical_compute_scale="O(n x 4 classes) Euclidean distance per instance",
         independence_or_resampling="deterministic given the train-split centroids; no resampling",
         source="run_feature_ood.py:14-54"),
    dict(signal="ood_knn_mean_dist", category="feature_typicality",
         input_info_kind="instance features (8-dim PCA) + train-split instances; does not read p_hat",
         extra_circuit_executions=0, total_shots_used=0, shots_per_subrun="n/a",
         uses_dev_labels=False, training_steps=0, free_parameters=0,
         classical_compute_scale="O(n x |train|) k-NN distance per instance",
         independence_or_resampling="deterministic given the train split; no resampling",
         source="run_feature_ood.py:14-54"),
    dict(signal="llm_review", category="post_hoc_learned",
         input_info_kind="text rendering of the shared record's measured class distribution (p_hat) and the predicted label; does not read raw features",
         extra_circuit_executions=0, total_shots_used=1024, shots_per_subrun="n/a (reads the summed p_hat, textually rendered)",
         uses_dev_labels=False, training_steps=0,
         free_parameters="0 (frozen pretrained language model, zero-shot, not fine-tuned)",
         classical_compute_scale="2 LM forward passes per instance (prefix-free choice scoring)",
         independence_or_resampling="deterministic given the fixed model, prompt template, and rendered p_hat; no resampling",
         source="run_posthoc_llm.py:51-118 (render_state consumes p_hat)"),
]


def main() -> None:
    out = {
        "experiment": "p1_signal_cost_table",
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 6, Table 9",
        "method": "classification read directly from each signal's generating code (see each row's `source`); no new computation, no quantum execution",
        "note_on_scope": (
            "The design document's section-6 remark (restated from VERSION.md v2.4 item B3) that "
            "\"13 signals need no additional circuit execution\" is corrected by this table to "
            "exactly one exception: meta_vqc trains and runs a second parameterised circuit. "
            "Readers should use the per-row input_info_kind column, not a single rolled-up count, "
            "to judge which signals depend on the shared shot record p_hat versus on raw input "
            "features alone -- the two groups do not coincide with any previously stated count in "
            "this repository's documentation, and this table is the first one computed by reading "
            "the code line by line rather than estimating."
        ),
        "rows": ROWS,
    }
    dest = ROOT / "results" / "signal_cost_table.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
