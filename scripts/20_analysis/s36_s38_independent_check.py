"""Recompute the v18 section 6 acceptance sample directly from frozen probability arrays."""

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

RESULTS = Path(__file__).resolve().parents[2] / "results"
SHOTS = (64, 128, 256, 512, 1024)
SHOTS_WIDE = (32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
DSHOT = (0.01, 0.05, 0.10)
LAM = np.round(np.linspace(0.02, 0.60, 20), 4)
TAGS = ("q12_ts", "sb_ts", "mg_ts", "q12_ts_cf", "sb_ts_cf")
BASE = [(f"M{m}", (m,)) for m in SHOTS] + [("ladder", SHOTS)]
WIDE = [(f"M{m}", (m,)) for m in SHOTS_WIDE] + [
    ("L5", SHOTS),
    ("L3", (64, 256, 1024)),
    ("L2", (64, 1024)),
    ("L2lo", (32, 512)),
]
CELLS = {
    64: BASE[:1],
    128: BASE[:2] + [("L2s", SHOTS[:2])],
    256: BASE[:3] + [("L3s", SHOTS[:3])],
}
counts = {}
mismatches = []
max_abs = {}
hashes = {}


def load(path):
    raw = path.read_bytes()
    hashes[path.name] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def check(area, where, actual, stored):
    counts[area] = counts.get(area, 0) + 1
    if isinstance(actual, (float, np.floating)) and stored is not None:
        diff = abs(float(actual) - stored)
        max_abs[area] = max(max_abs.get(area, 0), diff)
        match = diff <= 1e-12
    else:
        match = actual == stored
    if not match:
        mismatches.append((area, where, actual, stored))


@cache
def bounds(m, level, tau):
    k = np.arange(m + 1)
    low, high = np.zeros(m + 1), np.ones(m + 1)
    low[1:] = beta.ppf(level / 2, k[1:], m - k[1:] + 1)
    high[:-1] = beta.ppf(1 - level / 2, k[:-1] + 1, m - k[:-1])
    a, b = [np.maximum((v - tau) / (1 - tau), (tau - v) / tau) for v in (low, high)]
    return np.where((low <= tau) & (tau <= high), 0, np.minimum(a, b)), np.maximum(a, b)


def draw(p, stages, key):
    rng = np.random.default_rng(key)
    return np.cumsum(
        [rng.binomial(delta, p) for delta in np.diff((0, *stages))], axis=0
    )


def decide(trajectory, stages, threshold, dshot, tau):
    # Each input is decided at the first stage whose confidence interval resolves the threshold.
    low, high = zip(*(bounds(m, dshot / len(stages), tau) for m in stages))
    accept = np.stack([b[k] > threshold for b, k in zip(low, trajectory)])
    reject = np.stack([b[k] < threshold for b, k in zip(high, trajectory)])
    resolved = accept | reject
    stage = np.where(resolved.any(axis=0), resolved.argmax(axis=0), len(stages) - 1)
    ids = np.arange(len(stage))
    used = np.array(stages)[stage]
    return accept[stage, ids], trajectory[stage, ids] / used >= tau, used, stage + 1


def calibration(policies, p, y, key, tau, shared=None):
    shape = (2, len(policies) * 3, len(LAM))
    accepted, wrong = np.zeros(shape, int), np.zeros(shape, int)
    shots, rounds = np.zeros(shape[1:]), np.zeros(shape[1:])
    for i, (_, stages) in enumerate(policies):
        samples = (
            draw(p, stages, key)
            if shared is None
            else shared[[SHOTS.index(m) for m in stages]]
        )
        for j, delta in enumerate(DSHOT):
            c = i * 3 + j
            for h, lam in enumerate(LAM):
                a, pred, used, ran = decide(samples, stages, lam, delta, tau)
                for label in (0, 1):
                    selected = a & (y == label)
                    accepted[label, c, h] = selected.sum()
                    wrong[label, c, h] = (selected & (pred != y)).sum()
                shots[c, h], rounds[c, h] = used.mean(), ran.mean()
    return accepted, wrong, shots, rounds


def tail(errors, accepted, target):
    return np.where(accepted > 0, binom.cdf(errors, accepted, target), 1.0)


def fs(p, level):
    return np.logical_and.accumulate((p <= level)[:, ::-1], axis=1)[:, ::-1]


def fallback(p, weight, level):
    mask = np.zeros(p.shape, bool)
    initial = (1 - weight) * level / len(LAM)
    for c, row in enumerate(p):
        available = weight * level
        for h in range(len(LAM) - 1, -1, -1):
            available += initial
            if available > 0 and row[h] <= available:
                mask[c, h] = True
            else:
                available = 0
    return mask


def deployment(
    mask, policies, m, shots, rounds, budget, chi, n, data, seed, tau, alpha
):
    shifted = shots + chi * (rounds - 1)
    candidates = np.argwhere(mask & (shifted <= budget + 1e-9))
    if not len(candidates):
        return None
    c, h = max(candidates, key=lambda v: m[tuple(v)])
    name, stages = policies[c // 3]
    lam, dsh = float(LAM[h]), DSHOT[c % 3]
    a, pred, used, ran = decide(
        draw(data["test"], stages, 2000 + seed), stages, lam, dsh, tau
    )
    risk = float((pred[a] != data["yt"][a]).mean()) if a.any() else None
    return dict(
        policy=name,
        **{"lambda": lam},
        dshot=dsh,
        cal_cov=float(m[c, h] / n),
        cal_cost=float(shifted[c, h]),
        test_cov=float(a.mean()),
        test_risk=risk,
        test_cost=float(used.mean()),
        held=risk is not None and risk <= alpha,
        cal_mean_shots=float(shots[c, h]),
        cal_mean_rounds=float(rounds[c, h]),
        test_mean_shots=float(used.mean()),
        test_mean_rounds=float(ran.mean()),
    )


def check_dep(area, where, ours, stored):
    check(area, where + ".exists", ours is not None, stored is not None)
    if ours is not None and stored is not None:
        for k, v in ours.items():
            if k in stored:
                check(area, where + "." + k, v, stored[k])


def s36(row, data, seed, label):
    for setting in ("overall", "classwise"):
        tau = 0.5 if setting == "overall" else float(data["yd"].mean())
        alpha = 0.8 * data["dev_error"]
        my, ky, shots, rounds = calibration(
            BASE, data["cal"], data["yc"], 1000 + seed, tau
        )
        m, k = my.sum(0), ky.sum(0)
        if setting == "overall":
            p = tail(k, m, alpha)
        else:
            a = np.array(
                [
                    0.8 * np.mean((data["dev"][data["yd"] == y] >= tau) != y)
                    for y in (0, 1)
                ]
            )
            p = tail(ky, my, a[:, None, None]).max(0)
            p[(my == 0).any(0)] = np.nan
            if (a == 0).any():
                p.fill(np.nan)
        for w in (0, 0.5):
            key = f"fb_w{w}_d3"
            mask = fallback(p, w, 0.1 / 54)
            stored = row[setting]["procedures"][key]
            where = f"{label}.{setting}.{key}"
            check(
                "S36",
                where + ".rejected",
                "".join(np.where(mask.ravel(), "1", "0")),
                stored["rejected"],
            )
            ours = deployment(
                mask,
                BASE,
                m,
                shots,
                rounds,
                256,
                0,
                len(data["yc"]),
                data,
                seed,
                tau,
                alpha,
            )
            check_dep("S36", where, ours, stored["by_budget"]["256"])


def s37(row, data, seed, label):
    my, ky, shots, rounds = calibration(WIDE, data["cal"], data["yc"], 1000 + seed, 0.5)
    m, k = my.sum(0), ky.sum(0)
    alpha = data["dev_error"]
    p = tail(k, m, alpha)
    for chi, b in ((64, 512), (0, 256)):
        key = f"rho=1.0|chi={chi}|B={b}"
        stored = row["cells"][key]
        result = {}
        for kind, chains in (
            ("all", 45),
            ("fix", 33),
            ("fixB", 27 if b == 512 else 21),
        ):
            mask = fs(p[:chains], 0.1 / (3 * chains))
            ours = deployment(
                mask,
                WIDE,
                m[:chains],
                shots[:chains],
                rounds[:chains],
                b,
                chi,
                len(data["yc"]),
                data,
                seed,
                0.5,
                alpha,
            )
            check_dep("S37", f"{label}.{key}.{kind}", ours, stored["deploy"][kind])
            result[kind] = ours["test_cov"] if ours else 0.0
        check("S37", f"{label}.{key}.g1", result["all"] - result["fix"], stored["g1"])


def s38(row, data, seed, label, tag_index):
    yc = data["yc"]
    shared = draw(data["cal"], SHOTS, 1000 + seed)
    alpha = 0.8 * data["dev_error"]
    for n, R in ((390, 256), (1500, 64), (500, 128)):
        full = n == len(yc)
        nkey = "full" if full else str(n)
        stored = row["cells"][f"n={nkey}|R={R}"][0]
        check("S38", f"{label}.{n}.{R}.r", None if full else 0, stored["r"])
        if full:
            subset = np.arange(n)
        else:
            rng = np.random.default_rng([38001, tag_index, seed, 0, n])
            groups = [np.flatnonzero(yc == y) for y in (0, 1)]
            c1 = rng.binomial(n, yc.mean())
            while c1 > len(groups[1]) or n - c1 > len(groups[0]):
                c1 = rng.binomial(n, yc.mean())
            subset = np.r_[
                rng.permutation(groups[0])[: n - c1], rng.permutation(groups[1])[:c1]
            ]
            check(
                "S38",
                f"{label}.{n}.{R}.c1",
                int(yc[subset].sum()),
                row["draws"][nkey][0]["c1"],
            )
        group = CELLS[R]
        my, ky, shots, rounds = calibration(
            group, data["cal"][subset], yc[subset], 1000 + seed, 0.5, shared[:, subset]
        )
        m, k = my.sum(0), ky.sum(0)
        p = tail(k, m, alpha)
        level = 0.1 / (3 * p.shape[0])
        for proc, mask in (
            ("fs", fs(p, level)),
            ("bonf", p <= level / 20),
            ("fb0", fallback(p, 0, level)),
        ):
            check(
                "S38",
                f"{label}.{n}.{R}.{proc}.cert",
                int(mask.sum()),
                stored[proc]["n_certified"],
            )
            if proc == "fs":
                for c, prefix in enumerate(mask.sum(1)):
                    check(
                        "S38",
                        f"{label}.{n}.{R}.prefix.{c}",
                        int(prefix),
                        stored[proc]["chain_prefix_len"][
                            f"{group[c // 3][0]}|dshot={DSHOT[c % 3]}"
                        ],
                    )
            for budget in SHOTS:
                if budget > R:
                    break
                ours = deployment(
                    mask, group, m, shots, rounds, budget, 0, n, data, seed, 0.5, alpha
                )
                check_dep(
                    "S38",
                    f"{label}.{n}.{R}.{proc}.{budget}",
                    ours,
                    stored[proc]["by_budget"][str(budget)],
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="New JSON path for the verification record",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    samples = {}
    for idx, tag in enumerate(TAGS):
        results = [
            load(RESULTS / f"{stem}_{tag}.json")["per_seed"]
            for stem in (
                "cc_s36_fallback",
                "cc_s37_regime_map",
                "cc_s38_calibration_budget",
            )
        ]
        samples[tag] = [r["seed"] for r in results[0][:2]]
        for seed in samples[tag]:
            path = RESULTS / "instances" / f"cc_{tag}_seed{seed}.npz"
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[f"p_exact_{k}"][:, 1] for k in ("dev", "cal", "test")}
                data.update(
                    {
                        short: z[f"y_{k}"]
                        for short, k in zip(("yd", "yc", "yt"), ("dev", "cal", "test"))
                    }
                )
                data["dev_error"] = np.mean(z["p_exact_dev"].argmax(1) != data["yd"])
            rows = [next(r for r in family if r["seed"] == seed) for family in results]
            label = f"{tag}/{seed}"
            s36(rows[0], data, seed, label)
            s37(rows[1], data, seed, label)
            s38(rows[2], data, seed, label, idx)
        print(tag, samples[tag], "cumulative mismatches", len(mismatches), flush=True)
    payload = {
        "samples": samples,
        "counts": counts,
        "max_abs": max_abs,
        "mismatches": mismatches,
        "inputs_sha256": hashes,
    }
    print(
        json.dumps({k: v for k, v in payload.items() if k != "inputs_sha256"}, indent=2)
    )
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
