"""Core experiment: selective quantum advantage (A) and abstention-signal provenance (C).

Usage (qja conda env):
  python scripts/10_experiments/run_core.py --seeds 0 1 2 3 4 --layers 3 --shots 1024 --depol 0.0
  python scripts/10_experiments/run_core.py --seeds 0 1 2 3 4 --layers 3 --shots 1024 --depol 0.01

Writes one JSON per configuration into results/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqa_core as S

# Three provenance categories, not two.  The JEV meta-question arms (appendix A 8.2) ask a second
# judgment without any extra supervision; the learned arms additionally consume labelled
# development data, which is a strictly stronger setting and must be reported separately.
PROCESS_SIGNALS = ("margin", "confidence", "neg_entropy", "neg_var_Z", "boot_stability")
META_SIGNALS = ("repeat_consensus",)
LEARNED_SIGNALS = ("aux_input", "aux_input_probs", "aux_sorted", "meta_vqc")
POSTHOC_SIGNALS = META_SIGNALS + LEARNED_SIGNALS
CATEGORY = {**{n: "judgment_process" for n in PROCESS_SIGNALS},
            **{n: "post_hoc_meta" for n in META_SIGNALS},
            **{n: "post_hoc_learned" for n in LEARNED_SIGNALS}}


def _oof_folds(n, seed, k=2):
    idx = np.random.default_rng(seed + 777).permutation(n)
    return [np.sort(part) for part in np.array_split(idx, k)]


def _fit_logreg_correctness(feat_tr, correct_tr, feat_te, seed):
    if correct_tr.all() or (~correct_tr).all():
        return np.full(len(feat_te), 0.5)
    clf = LogisticRegression(max_iter=4000, random_state=seed).fit(feat_tr, correct_tr.astype(int))
    return clf.predict_proba(feat_te)[:, list(clf.classes_).index(1)]


def aux_predictor_signals(x_dev, p_dev, correct_dev, x_val, p_val, seed):
    """Post-hoc evaluator: a separate predictor of 'was the quantum judgment right?'.

    Two variants:
      * aux_input       -- sees the instance features only (the purest post-hoc arm);
      * aux_input_probs -- also sees the measured class distribution (the steelman arm: handed the
                           judgment by-products as well, so if post-hoc evaluation can ever work,
                           this is the arm that should show it).

    Dev-side scores are produced out-of-fold (2-fold inside dev) so that the gate threshold is
    never chosen from in-sample predictions; val-side scores come from a fit on the whole dev split.
    """
    sd = np.sort(p_dev, axis=1)[:, ::-1]
    sv = np.sort(p_val, axis=1)[:, ::-1]
    feats = {"aux_input": (x_dev, x_val),
             "aux_input_probs": (np.hstack([x_dev, p_dev]), np.hstack([x_val, p_val])),
             # representational steelman: the order statistics are handed over directly, so
             # margin is a linear function of the features.  This separates "the post-hoc learner
             # lacks the information" from "the post-hoc learner cannot represent it".
             "aux_sorted": (np.hstack([x_dev, sd]), np.hstack([x_val, sv]))}
    dev_out, val_out = {}, {}
    folds = _oof_folds(len(x_dev), seed)
    for name, (fd, fv) in feats.items():
        oof = np.empty(len(x_dev))
        for i, hold in enumerate(folds):
            tr = np.setdiff1d(np.arange(len(x_dev)), hold)
            oof[hold] = _fit_logreg_correctness(fd[tr], correct_dev[tr], fd[hold], seed + i)
        dev_out[name] = oof
        val_out[name] = _fit_logreg_correctness(fd, correct_dev, fv, seed)
    return dev_out, val_out


def _train_meta_vqc_once(x_tr, correct_tr, x_te, seed, n_layers, depol=0.0, steps=160):
    import torch
    torch.manual_seed(seed + 9000)
    circuit = S.make_qnode(n_layers, 0.0)
    w = (0.1 * torch.randn(S.weight_shape(n_layers), dtype=torch.float64)).requires_grad_(True)
    xt = torch.tensor(x_tr, dtype=torch.float64)
    yt = torch.tensor(correct_tr.astype(np.int64), dtype=torch.long)
    opt = torch.optim.Adam([w], lr=0.08)
    for _ in range(steps):
        opt.zero_grad()
        p = circuit(xt, w).clamp_min(1e-12)
        # collapse the 4 readout outcomes into a binary "not correct / correct" head
        p2 = torch.stack([p[:, 0] + p[:, 1], p[:, 2] + p[:, 3]], dim=1).clamp_min(1e-12)
        loss = torch.nn.functional.nll_loss(p2.log(), yt)
        loss.backward()
        opt.step()
    pv = S.vqc_exact_probs(x_te, w.detach(), n_layers, depol)
    return pv[:, 2] + pv[:, 3]   # P(correct)


def meta_vqc_signals(split, correct_dev, seed, n_layers, depol=0.0):
    """Quantum meta-question: a second VQC asked 'is the primary judgment on this instance right?'.

    The direct quantum analogue of the JEV meta-questions (Noul) that failed in appendix A 8.2.
    Dev-side scores are out-of-fold, val-side from a fit on the whole dev split.  The meta circuit
    is read out under the same depolarizing level as the primary circuit, so neither arm gets a
    quieter device than the other.
    """
    folds = _oof_folds(len(split.x_dev), seed)
    oof = np.empty(len(split.x_dev))
    for i, hold in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(split.x_dev)), hold)
        oof[hold] = _train_meta_vqc_once(split.x_dev[tr], correct_dev[tr], split.x_dev[hold],
                                         seed + i, n_layers, depol)
    val = _train_meta_vqc_once(split.x_dev, correct_dev, split.x_val, seed, n_layers, depol)
    return oof, val


def run_one(seed: int, n_layers: int, shots: int, depol: float, steps: int, n_chunks: int) -> dict:
    t0 = time.time()
    split = S.build_split(seed)
    w, tinfo = S.train_vqc(split, seed, n_layers=n_layers, steps=steps)

    p_dev_exact = S.vqc_exact_probs(split.x_dev, w, n_layers, depol)
    p_val_exact = S.vqc_exact_probs(split.x_val, w, n_layers, depol)

    rng = np.random.default_rng(10_000 + seed)
    rec_dev = S.sample_shots(p_dev_exact, shots, rng, n_chunks=n_chunks)
    rec_val = S.sample_shots(p_val_exact, shots, rng, n_chunks=n_chunks)

    # ---- all signals read off the SAME shot record (appendix A 8.2) --------------------
    sig_dev = S.process_signals(rec_dev, rng)
    sig_val = S.process_signals(rec_val, rng)
    sig_dev.update(S.posthoc_quantum_signals(rec_dev))
    sig_val.update(S.posthoc_quantum_signals(rec_val))

    q_pred_dev = rec_dev["p_hat"].argmax(axis=1)
    q_pred_val = rec_val["p_hat"].argmax(axis=1)
    corr_dev = q_pred_dev == split.y_dev
    corr_val = q_pred_val == split.y_val

    aux_dev, aux_val = aux_predictor_signals(split.x_dev, rec_dev["p_hat"], corr_dev,
                                             split.x_val, rec_val["p_hat"], seed)
    sig_dev.update(aux_dev)
    sig_val.update(aux_val)

    meta_dev, meta_val = meta_vqc_signals(split, corr_dev, seed, n_layers, depol)
    sig_dev["meta_vqc"], sig_val["meta_vqc"] = meta_dev, meta_val

    # ---- classical arms ---------------------------------------------------------------
    cls = S.classical_baselines(split, seed, tinfo["n_params"])
    cls_summary = {}
    for name, d in cls.items():
        pv, pd = d["val"], d["dev"]
        c_val = pv.argmax(1) == split.y_val
        c_dev = pd.argmax(1) == split.y_dev
        srt_v = np.sort(pv, axis=1)[:, ::-1]
        srt_d = np.sort(pd, axis=1)[:, ::-1]
        m_val, m_dev = srt_v[:, 0] - srt_v[:, 1], srt_d[:, 0] - srt_d[:, 1]
        cls_summary[name] = {
            "n_params": d["n_params"],
            "accuracy_val": float(c_val.mean()),
            "accuracy_dev": float(c_dev.mean()),
            "ece_val": S.ece(pv, split.y_val),
            "brier_val": S.brier(pv, split.y_val),
            "auroc_margin": S.auroc(m_val, c_val),
            "separation_margin": S.separation(m_val, c_val),
            "risk_coverage_margin": S.risk_coverage(m_dev, m_val, c_val),
        }

    # ---- quantum summary --------------------------------------------------------------
    q_summary = {
        "n_params": tinfo["n_params"],
        "accuracy_val": float(corr_val.mean()),
        "accuracy_dev": float(corr_dev.mean()),
        "accuracy_val_exact": float((p_val_exact.argmax(1) == split.y_val).mean()),
        "ece_val": S.ece(rec_val["p_hat"], split.y_val),
        "brier_val": S.brier(rec_val["p_hat"], split.y_val),
        "reliability_val": S.reliability_bins(rec_val["p_hat"], split.y_val),
        "train_info": tinfo,
    }

    signals = {}
    for name in list(PROCESS_SIGNALS) + list(POSTHOC_SIGNALS):
        if name not in sig_val:
            continue
        signals[name] = {
            "provenance": CATEGORY[name],
            "auroc": S.auroc(sig_val[name], corr_val),
            "separation": S.separation(sig_val[name], corr_val),
            "mean_correct": float(sig_val[name][corr_val].mean()) if corr_val.any() else None,
            "mean_incorrect": float(sig_val[name][~corr_val].mean()) if (~corr_val).any() else None,
            "value_range": [float(sig_val[name].min()), float(sig_val[name].max())],
            "risk_coverage": S.risk_coverage(sig_dev[name], sig_val[name], corr_val),
        }

    # ---- headline selective-advantage numbers -----------------------------------------
    rc_margin = signals["margin"]["risk_coverage"]
    advantage = {}
    for cname, cs in cls_summary.items():
        advantage[cname] = {
            "classical_full_accuracy_val": cs["accuracy_val"],
            "vs_classical_full_coverage": S.break_even_coverage(rc_margin, cs["accuracy_val"]),
            "iso_coverage": [
                {"target_coverage": a["target_coverage"],
                 "quantum_selective_accuracy": a["selective_accuracy"],
                 "classical_selective_accuracy": b["selective_accuracy"],
                 "delta_quantum_minus_classical": (a["selective_accuracy"] - b["selective_accuracy"])
                 if (a["n_selected"] and b["n_selected"]) else None}
                for a, b in zip(rc_margin, cs["risk_coverage_margin"])
            ],
        }

    return {
        "seed": seed,
        "config": {"n_layers": n_layers, "shots": shots, "depolarizing": depol,
                   "shot_chunks": n_chunks, "train_steps": steps},
        "split_meta": split.meta,
        "quantum": q_summary,
        "classical": cls_summary,
        "signals": signals,
        "selective_advantage": advantage,
        "wall_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--depol", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()

    runs = []
    for s in a.seeds:
        r = run_one(s, a.layers, a.shots, a.depol, a.steps, a.chunks)
        print(f"[seed {s}] q_acc={r['quantum']['accuracy_val']:.4f} "
              f"logreg={r['classical']['logreg']['accuracy_val']:.4f} "
              f"mlp={r['classical']['mlp_matched']['accuracy_val']:.4f} "
              f"centroid={r['classical']['centroid']['accuracy_val']:.4f} "
              f"c*(vs logreg)={r['selective_advantage']['logreg']['vs_classical_full_coverage']['c_star']:.2f} "
              f"({r['wall_seconds']}s)", flush=True)
        runs.append(r)

    tag = a.tag or f"L{a.layers}_s{a.shots}_d{a.depol}"
    out = {"experiment": "core_selective_quantum_advantage", "tag": tag,
           "provenance": S.provenance(), "runs": runs}
    p = S.dump(out, S.RESULTS / f"core_{tag}.json")
    print("wrote", p)


if __name__ == "__main__":
    main()
