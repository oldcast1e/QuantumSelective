"""E0: the 13th signal (`llm_review`) at instance level, merged onto the E0 dump by identifier.

Design source: docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 3 item 3 -- "the LM arm is dumped once more
at instance level on the same split with the same identifiers".  Without this, E2's paired
comparison would be promised over 13 signals while only 12 exist as per-instance scores, which the
first audit flagged as a scope mismatch (audit item 8-a).

How it stays consistent with the published LM arm
-------------------------------------------------
`run_posthoc_llm.py` is imported read-only and its `render_state` and `OPTIONS` are reused
verbatim, so the prompt and the option set are byte-identical to the stored
`results/posthoc_llm_review.json` run.  The VQC pipeline is replayed with the same legacy stream
(`default_rng(10_000 + seed)`, dev then val), so the shot record the LM sees is the same record the
other twelve signals were read from -- the one-record rule of appendix A 8.2.

Output
------
  * `results/p1_llm_instances_<tag>.json`                  -- aggregate, AUROC and provenance
  * `results/instances/<merged_tag>_seed<k>_<split>.npz`   -- the E0 record plus `llm_review`
The source instance files are never modified; the merge writes new files under a new tag.

A reproduction check against `posthoc_llm_review.json` is included: `llm_review` AUROC must match
the stored value with max absolute error 0.

Usage (qja env, needs the local model directory):
  python scripts/10_experiments/p1_dump_llm.py --seeds 0 --tag smoke_L3_s1024_noiseless
  python scripts/10_experiments/p1_dump_llm.py --check-only          # model + prompt check, no run
  python scripts/10_experiments/p1_dump_llm.py --seeds 0 --limit 8   # plumbing smoke, no merge
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S          # noqa: E402
import p1_core_ext as X       # noqa: E402

try:
    import run_posthoc_llm as LLM   # noqa: E402  (read-only reuse of the prompt and the read-out)
    _IMPORT_ERROR = None
except Exception as exc:            # noqa: BLE001
    LLM, _IMPORT_ERROR = None, exc


def load_model(model_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mdir = Path(model_dir)
    if not (mdir / "config.json").exists():
        raise SystemExit(f"local model not found: {mdir}\n"
                         "set ICOIN_SQA_LLM_DIR or pass --model; the LM arm is the only part of "
                         "E0 that needs it, and skipping it leaves E2 with 12 signals.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(mdir), local_files_only=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return tok, model, pad_id, device, mdir


def score_split(tok, model, pad_id, device, p_hat: np.ndarray, shots: int,
                limit: int | None = None) -> np.ndarray:
    from quantumjevadapt import jev
    preds = p_hat.argmax(1)
    n = len(preds) if limit is None else min(limit, len(preds))
    out = np.full(len(preds), np.nan)
    for i in range(n):
        ch = jev.prepare_choice(tok, LLM.render_state(p_hat[i], int(preds[i]), shots),
                                LLM.OPTIONS, gold=0)
        r = jev.suffix_readout(model, ch, pad_id, device)
        out[i] = r["probabilities"][0]            # P("the predicted class is correct")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--tag", type=str, default="p1_main_L3_s1024_noiseless",
                    help="tag of the E0 instance files to merge onto")
    ap.add_argument("--merged-tag", type=str, default="",
                    help="tag of the merged 13-signal files (default: <tag>_llm13)")
    ap.add_argument("--model", type=str, default=str(LLM.DEFAULT_MODEL) if LLM else "")
    ap.add_argument("--limit", type=int, default=0,
                    help="score only the first N instances per split; plumbing smoke, no merge")
    ap.add_argument("--check-only", action="store_true",
                    help="load the model, render one prompt, do one read-out, then stop")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reason", type=str, default="")
    a = ap.parse_args()

    if LLM is None:
        raise SystemExit(f"cannot import run_posthoc_llm (the prompt source): {_IMPORT_ERROR}")
    merged_tag = a.merged_tag or f"{a.tag}_llm13"
    limit = a.limit or None

    tok, model, pad_id, device, mdir = load_model(a.model)
    print(f"loaded {mdir.name} on {device}", flush=True)

    if a.check_only:
        from quantumjevadapt import jev
        p = np.array([0.55, 0.25, 0.15, 0.05])
        prompt = LLM.render_state(p, 0, a.shots)
        ch = jev.prepare_choice(tok, prompt, LLM.OPTIONS, gold=0)
        r = jev.suffix_readout(model, ch, pad_id, device)
        print(json.dumps({"model": mdir.name, "device": device,
                          "prompt_sha256": X.sha256_bytes(prompt.encode()),
                          "prompt_chars": len(prompt),
                          "options": LLM.OPTIONS,
                          "p_correct_on_a_synthetic_state": float(r["probabilities"][0])},
                         indent=2, ensure_ascii=False))
        return

    out_path = S.RESULTS / f"p1_llm_instances_{a.tag}.json"
    guard = X.guard_output(out_path, force=a.force, reason=a.reason)

    stored = None
    p_stored = S.RESULTS / "posthoc_llm_review.json"
    if p_stored.exists():
        stored = {r["seed"]: r for r in
                  json.loads(p_stored.read_text(encoding="utf-8"))["runs"]}

    runs = []
    for seed in a.seeds:
        t0 = time.time()
        split = X.build_split_three_way_ids(seed)
        w, _ = S.train_vqc(split, seed, n_layers=a.layers, steps=a.steps)
        pe_dev = S.vqc_exact_probs(split.x_dev, w, a.layers, a.depol)
        pe_val = S.vqc_exact_probs(split.x_val, w, a.layers, a.depol)
        rng = np.random.default_rng(X.MEASUREMENT_STREAM_OFFSET + seed)
        rec_dev = S.sample_shots(pe_dev, a.shots, rng, n_chunks=a.chunks)
        rec_val = S.sample_shots(pe_val, a.shots, rng, n_chunks=a.chunks)

        s_dev = score_split(tok, model, pad_id, device, rec_dev["p_hat"], a.shots, limit)
        s_val = score_split(tok, model, pad_id, device, rec_val["p_hat"], a.shots, limit)
        corr_val = rec_val["p_hat"].argmax(1) == split.y_val

        row = {"seed": seed, "n_scored_dev": int(np.isfinite(s_dev).sum()),
               "n_scored_val": int(np.isfinite(s_val).sum()),
               "partial": limit is not None,
               "config": {"n_layers": a.layers, "shots": a.shots, "depolarizing": a.depol,
                          "model": mdir.name, "zero_shot": True,
                          "readout": "jev.suffix_readout",
                          "prompt_source": "run_posthoc_llm.render_state (reused verbatim)"}}
        if limit is None:
            row["llm_review"] = {
                "provenance": "post_hoc_evaluation",
                "auroc": S.auroc(s_val, corr_val),
                "separation": S.separation(s_val, corr_val),
                "value_range": [float(s_val.min()), float(s_val.max())],
            }
            if stored and seed in stored:
                row["reproduction_check"] = {
                    "reference_file": "posthoc_llm_review.json",
                    "criterion": "max absolute error 0.0",
                    "max_abs_err_auroc": float(abs(row["llm_review"]["auroc"]
                                                   - stored[seed]["llm_review"]["auroc"])),
                }
            merged = {}
            for which, rec, scores, ids in (
                    ("dev", rec_dev, s_dev, split.ids["dev"]),
                    ("val", rec_val, s_val, split.ids["val"])):
                src = X.INSTANCES_DIR / f"{a.tag}_seed{seed}_{which}.npz"
                if not src.exists():
                    raise SystemExit(f"E0 instance file missing: {src}\n"
                                     "run p1_dump_core.py with the same --tag first.")
                merged[which] = X.merge_signal_into_instances(
                    src, X.INSTANCES_DIR / f"{merged_tag}_seed{seed}_{which}.npz",
                    "llm_review", split.ids["dev"], s_dev, ids, scores)
            row["merged_instances"] = merged
        row["wall_seconds"] = round(time.time() - t0, 1)
        runs.append(row)
        print(f"[seed {seed}] scored dev/val = {row['n_scored_dev']}/{row['n_scored_val']}"
              + (f" auroc={row['llm_review']['auroc']:.4f}" if limit is None else " (partial)")
              + f" ({row['wall_seconds']}s)", flush=True)

    out = {
        "experiment": "p1_e0_llm_instance_dump",
        "tag": a.tag, "merged_tag": merged_tag,
        "design_source": "docs/03_protocols/02_P1P2_보강실험_설계_v02.md section 3 item 3",
        "reused_asset": str((Path(LLM.QJA_ROOT) / "quantumjevadapt" / "jev.py").as_posix()),
        "note": "proprietary JEV API not used; local Qwen3 zero-shot through the open Choice "
                "read-out, prompt reused verbatim from run_posthoc_llm.py",
        "provenance": X.provenance_ext(split_protocol="3way_50_25_25",
                                       rng_convention=X.RNG_CONVENTION_LEGACY,
                                       release_bundle=X.file_ref(X.RELEASE_DIR / "manifest.json"),
                                       rerun_count=guard["rerun_count"]),
        "rerun_bookkeeping": guard,
        "runs": runs,
    }
    print("wrote", S.dump(out, out_path))


if __name__ == "__main__":
    main()
