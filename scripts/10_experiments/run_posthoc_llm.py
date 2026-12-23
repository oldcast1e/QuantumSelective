"""Strongest post-hoc abstention arm: a local judgment model asked to review the quantum decision.

Why this arm exists
-------------------
Appendix A 8.2 explains the failure of post-hoc abstention signals as follows: "is this judgment
clear?" is itself another judgment, so a hard instance stays hard for the evaluator.  The classical
auxiliary predictor and the meta-VQC in run_core.py are two instances of that arm.  This script
builds the strongest version we can: an actual probabilistic judgment model (a local Qwen3 model
driven through the open JEV-style Choice read-out) is handed the task description, the measured
class distribution and the proposed class, and is asked for the probability that the decision is
correct.  If even this arm fails to rank correct decisions above incorrect ones, the provenance
principle holds in the quantum setting against the strongest post-hoc competitor available.

Reused asset (read-only import, nothing copied, nothing modified)
----------------------------------------------------------------
`C:/AIMLAB/projects/QuantumJevAdapt/quantumjevadapt/jev.py`
    `prepare_choice`  -- builds the prefix-free option suffix trie over a chat-templated prompt;
    `suffix_readout`  -- teacher-forced suffix log-probabilities -> a normalised distribution over
                         the options.  This is an open re-implementation of the JEV Choice
                         mechanism.  The proprietary JEV API is NOT used anywhere in this project.
No fine-tuning is performed: the model is used zero-shot, so no QuantumJevAdapt checkpoint is needed.

Usage:
  python scripts/10_experiments/run_posthoc_llm.py --seeds 0 1 2 3 4 --layers 3 --shots 1024
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S

QJA_ROOT = Path(os.environ.get("QJA_ROOT", "C:/AIMLAB/projects/QuantumJevAdapt"))
sys.path.insert(0, str(QJA_ROOT))
from quantumjevadapt import jev  # noqa: E402  (read-only reuse, see module docstring)

DEFAULT_MODEL = Path(os.environ.get(
    "ICOIN_SQA_LLM_DIR",
    "D:/AIMLAB/projects/QuantumJevAdapt/models/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca"))

OPTIONS = ["The predicted class is correct", "The predicted class is wrong"]


def render_state(p_hat: np.ndarray, pred: int, shots: int) -> str:
    names = [str(c) for c in S.CLASS_LABELS]
    dist = ", ".join(f"digit {n}: {100*v:.1f}%" for n, v in zip(names, p_hat))
    return (
        "A variational quantum classifier labels 8x8 handwritten digit images that are known to be "
        f"one of the four digits {', '.join(names)}.\n"
        f"Each image is compressed to {S.N_QUBITS} principal components and angle-encoded on "
        f"{S.N_QUBITS} qubits; the class is read out from {len(S.READOUT_WIRES)} measured qubits"
        + (f" using {shots} shots.\n" if shots else " analytically.\n")
        + f"Measured class distribution: {dist}.\n"
        f"Proposed label: digit {names[pred]}.\n"
        "Decide whether this proposed label is correct."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    mdir = Path(a.model)
    if not (mdir / "config.json").exists():
        raise SystemExit(f"local model not found: {mdir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(mdir), local_files_only=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"loaded {mdir.name} on {device}", flush=True)

    runs = []
    for seed in a.seeds:
        t0 = time.time()
        # deterministic replay of the exact run_core.py pipeline for this seed
        split = S.build_split(seed)
        w, tinfo = S.train_vqc(split, seed, n_layers=a.layers, steps=a.steps)
        pe_dev = S.vqc_exact_probs(split.x_dev, w, a.layers, a.depol)
        pe_val = S.vqc_exact_probs(split.x_val, w, a.layers, a.depol)
        rng = np.random.default_rng(10_000 + seed)
        rec_dev = S.sample_shots(pe_dev, a.shots, rng, n_chunks=a.chunks)
        rec_val = S.sample_shots(pe_val, a.shots, rng, n_chunks=a.chunks)

        scored = {}
        for name, rec, y in (("dev", rec_dev, split.y_dev), ("val", rec_val, split.y_val)):
            p_hat = rec["p_hat"]
            preds = p_hat.argmax(1)
            out = np.empty(len(preds))
            for i in range(len(preds)):
                ch = jev.prepare_choice(tok, render_state(p_hat[i], int(preds[i]), a.shots),
                                        OPTIONS, gold=0)
                r = jev.suffix_readout(model, ch, pad_id, device)
                out[i] = r["probabilities"][0]       # P("correct")
            scored[name] = out
            print(f"  seed {seed} {name}: scored {len(preds)} instances", flush=True)

        corr_val = rec_val["p_hat"].argmax(1) == split.y_val
        sig_val, sig_dev = scored["val"], scored["dev"]
        rec_margin = np.sort(rec_val["p_hat"], 1)[:, ::-1]
        margin_val = rec_margin[:, 0] - rec_margin[:, 1]
        md = np.sort(rec_dev["p_hat"], 1)[:, ::-1]
        margin_dev = md[:, 0] - md[:, 1]

        runs.append({
            "seed": seed,
            "config": {"n_layers": a.layers, "shots": a.shots, "depolarizing": a.depol,
                       "model": mdir.name, "zero_shot": True, "readout": "jev.suffix_readout"},
            "quantum_accuracy_val": float(corr_val.mean()),
            "llm_review": {
                "provenance": "post_hoc_evaluation",
                "auroc": S.auroc(sig_val, corr_val),
                "separation": S.separation(sig_val, corr_val),
                "mean_correct": float(sig_val[corr_val].mean()) if corr_val.any() else None,
                "mean_incorrect": float(sig_val[~corr_val].mean()) if (~corr_val).any() else None,
                "value_range": [float(sig_val.min()), float(sig_val.max())],
                "risk_coverage": S.risk_coverage(sig_dev, sig_val, corr_val),
            },
            "margin_reference": {
                "provenance": "judgment_process",
                "auroc": S.auroc(margin_val, corr_val),
                "separation": S.separation(margin_val, corr_val),
                "risk_coverage": S.risk_coverage(margin_dev, margin_val, corr_val),
            },
            "wall_seconds": round(time.time() - t0, 1),
        })
        print(f"[seed {seed}] llm_review AUROC={runs[-1]['llm_review']['auroc']:.4f} "
              f"margin AUROC={runs[-1]['margin_reference']['auroc']:.4f} "
              f"({runs[-1]['wall_seconds']}s)", flush=True)

    out = {"experiment": "posthoc_llm_review", "provenance": S.provenance(),
           "reused_asset": str((QJA_ROOT / "quantumjevadapt" / "jev.py").as_posix()),
           "note": "proprietary JEV API not used; local Qwen3 zero-shot through the open Choice read-out",
           "runs": runs}
    print("wrote", S.dump(out, S.RESULTS / "posthoc_llm_review.json"))


if __name__ == "__main__":
    main()
