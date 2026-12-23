"""Reproduce Table 2 from the bundled scores or a fresh inference run."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from .resources import DATA, RUNS, SETTINGS, check, signature

ARCHIVE = DATA / "scores.csv"
VCD_PROTOCOL = {
    "schedule": "sigmoid", "num_steps": 1000, "noise_step": 500,
    "alpha": 1.0, "beta": 0.1, "seed": 0, "decoding": "greedy",
    "max_new_tokens": 16, "reference_commit": "d6568ff81b8fd306a49e630df44f2db5c2300191",
}
FIELDS = [
    "setting",
    "qid",
    "image",
    "cluster",
    "helpful",
    "em_hint",
    "margin",
    "neutral",
    "noop",
    "counter",
    "balanced",
    "vcd",
    "lqcd",
    "a-1.0",
    "a-0.5",
    "a-0.25",
    "a0.0",
    "a0.25",
    "a0.5",
    "a1.0",
]
SPLITS, SPLIT_SEED = 30, 7
BOOT, BOOT_SEED = 4000, 3
FIXED = (
    "no-op",
    "accept",
    "remove",
    "counter",
    "bal",
    "vcd",
    "lqcd",
    "lqcd_tuned",
    "lqcd_static",
)
ORDER = (
    "no-op",
    "remove",
    "accept",
    "counter",
    "bal",
    "vcd",
    "lqcd",
    "lqcd_tuned",
    "aoa",
    "best",
    "oracle_aoa",
)


def load(path=ARCHIVE, selected=None):
    """Validate full per-setting coverage before any calculation."""
    expected = list(SETTINGS) if selected is None else [selected]
    check(Path(path).is_file(), f"Missing scores: {path}")
    buf = Path(path).read_bytes()
    if Path(path).resolve() == ARCHIVE.resolve():
        check(
            hashlib.sha256(buf).hexdigest()
            == "1031cc4e93d27819b4c6b9fa02a97868b37e855de3b5bd000072767f9e38007f",
            "Archived score checksum failed",
        )
    elif selected and Path(path).suffix == ".csv":
        meta = Path(path).with_suffix(".json")
        check(meta.is_file(), "Missing run metadata")
        provenance = json.loads(meta.read_text("utf8"))
        check(
            provenance["setting"] == selected
            and not provenance.get("independent", False),
            "Run mode mismatch",
        )
        check(
            provenance["input"] == SETTINGS[selected]["content"]
            and provenance["model"] == SETTINGS[selected]["model"],
            "Input version mismatch",
        )
        if SETTINGS[selected]["vcd"]:
            check(provenance.get("vcd") == VCD_PROTOCOL, "VCD protocol mismatch")
        check(
            provenance["scores"] == hashlib.sha256(buf).hexdigest(),
            "Score file changed",
        )
    reader = csv.DictReader(io.StringIO(buf.decode("utf8")))
    check(reader.fieldnames == FIELDS, "Unexpected score columns")
    groups = {k: [] for k in expected}
    for n, row in enumerate(reader, 2):
        k = row["setting"]
        check(
            k in groups and None not in row and None not in row.values(),
            f"Unexpected record at {n}",
        )
        c = SETTINGS[k]
        for f in FIELDS[1:6]:
            row[f] = int(row[f])
        for f in ("helpful", "em_hint"):
            check(row[f] in (0, 1), f"Invalid polarity at {n}")
        row["margin"] = float(row["margin"])
        check(
            math.isfinite(row["margin"]) and -1e9 < row["margin"] <= 0,
            f"Bad margin at {n}",
        )
        for f in FIELDS[7:]:
            required = (
                c[f]
                if f in ("vcd", "lqcd")
                else f[1:] in c["strengths"]
                if f.startswith("a")
                else True
            )
            check(
                row[f] in (("0", "1") if required else ("",)),
                f"Invalid or missing {f} at {n}",
            )
            if required:
                row[f] = bool(int(row[f]))
        groups[k].append(row)
    for k, rows in groups.items():
        c = SETTINGS[k]
        keys = {(r["qid"], r["helpful"]) for r in rows}
        check(
            len(keys) == len(rows) == c["queries"], f"{k}: missing or duplicate queries"
        )
        check(
            {r["qid"] for r in rows} == set(range(c["questions"])),
            k + ": wrong question IDs",
        )
        check(
            {r["image"] for r in rows} == set(range(c["images"])),
            k + ": image mismatch",
        )
        check(
            signature([[r[f] for f in FIELDS[1:6]] for r in rows]) == c["layout"],
            k + ": changed grouping or labels",
        )
        by_id = {}
        for r in rows:
            check(
                by_id.setdefault(r["qid"], r["neutral"]) == r["neutral"],
                k + ": inconsistent neutral",
            )

    return groups


def folds(rows):
    """Keep both hints for each question on the same side of every split."""
    ids = sorted({r["qid"] for r in rows})
    rng = random.Random(SPLIT_SEED)
    for _ in range(SPLITS):
        rng.shuffle(ids)
        left = set(ids[: len(ids) // 2])
        a, b = [], []
        for i, r in enumerate(rows):
            (a if r["qid"] in left else b).append(i)
        yield a, b
        yield b, a


def best_tau(rows):
    """Maximize calibration accuracy. Ties retain the lowest threshold."""
    gains = {}
    for r in rows:
        v = r["margin"]
        gains[v] = gains.get(v, 0) + int(r["neutral"]) - int(r["helpful"])
    levels = sorted(gains)
    best, running, tau = 0, 0, -math.inf
    for i, v in enumerate(levels):
        running += gains[v]
        if running > best:
            best = running
            tau = (v + levels[i + 1]) / 2 if i + 1 < len(levels) else math.inf
    return tau


def crossfit(rows, strengths):
    """A held-out AoA vote uses the candidate margin and an out-of-fold threshold."""
    push, tuned = [0] * len(rows), [0] * len(rows)
    for fit, test in folds(rows):
        tau = best_tau([rows[i] for i in fit])
        if len(strengths) > 1:
            chosen = max(
                strengths + ["lqcd"], key=lambda name: sum(rows[i][name] for i in fit)
            )
        for i in test:
            push[i] += rows[i]["margin"] < tau
            if len(strengths) > 1:
                tuned[i] += rows[i][chosen]
    return push, tuned


def evaluate_setting(k, rows):
    c = SETTINGS[k]
    # The paper scores acceptance by the original polarity of each hint.
    pol = {
        name: [bool(r[col]) for r in rows]
        for name, col in [
            ("no-op", "noop"),
            ("accept", "helpful"),
            ("remove", "neutral"),
            ("counter", "counter"),
            ("bal", "balanced"),
            ("vcd", "vcd"),
            ("lqcd", "lqcd"),
        ]
        if col not in ("vcd", "lqcd") or c[col]
    }
    strengths = ["a" + a for a in c["strengths"]]
    push, tuned = crossfit(rows, strengths)
    if len(strengths) > 1:
        pol["lqcd_tuned"] = [v > SPLITS / 2 for v in tuned]
    elif strengths:
        pol["lqcd_static"] = [r[strengths[0]] for r in rows]
    pol["aoa"] = [
        bool(r["neutral"] if v > SPLITS / 2 else r["helpful"])
        for r, v in zip(rows, push)
    ]
    pol["oracle_aoa"] = [bool(r["helpful"] or r["neutral"]) for r in rows]
    rates = {p: mean(vals) for p, vals in pol.items()}
    best = max((name for name in FIXED if name in pol), key=rates.get)
    groups = [r["cluster"] for r in rows]
    return {
        "n": len(rows),
        "rates": rates,
        "best": best,
        "pushed": sum(x > SPLITS / 2 for x in push),
        "mcnemar": mcnemar(pol["aoa"], pol[best]),
        "bootstrap": cluster_bootstrap(groups, pol["aoa"], pol[best]),
    }


def mcnemar(a, b):
    """wins, losses and the exact two-sided McNemar p of outcome list a against b on the same queries"""
    w = sum(x and not y for x, y in zip(a, b))
    l = sum(y and not x for x, y in zip(a, b))
    m = w + l
    p = (
        1.0
        if m == 0
        else min(1.0, 2 * sum(comb(m, i) for i in range(min(w, l) + 1)) / 2**m)
    )
    return [int(w), int(l), float(p)]


def cluster_bootstrap(groups, a, b):
    """difference in pooled accuracy (points) between a and b: point estimate, percentile 95% CI and two-sided p,
    resampling whole clusters with replacement"""
    diff = np.array(a, float) - np.array(b, float)
    rng = np.random.default_rng(BOOT_SEED)
    ids = sorted(set(groups))
    pos = {g: i for i, g in enumerate(ids)}
    s = np.zeros(len(ids))
    c = np.zeros(len(ids))
    for g, d in zip(groups, diff):
        s[pos[g]] += d
        c[pos[g]] += 1
    point = 100 * s.sum() / c.sum()
    idx = rng.integers(0, len(ids), (BOOT, len(ids)))
    bs = 100 * s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 1.0 if point == 0 else min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return {
        "delta": float(point),
        "ci": [float(lo), float(hi)],
        "p": float(p),
        "n_groups": len(ids),
    }


def corrected_counts(pw, alpha=0.05):
    """pw: (p, is_win) per paired test; significant wins and losses after Holm (step-down) and Benjamini-Hochberg"""
    m = len(pw)
    order = sorted(range(m), key=lambda i: pw[i][0])
    holm = 0
    for k, i in enumerate(order):
        if pw[i][0] <= alpha / (m - k):
            holm = k + 1
        else:
            break
    bh = 0
    for k, i in enumerate(order):
        if pw[i][0] <= alpha * (k + 1) / m:
            bh = k + 1
    out = {}
    for name, n in (("holm", holm), ("bh", bh)):
        rej = order[:n]
        out[name] = {
            "sig_above": int(sum(pw[i][1] for i in rej)),
            "sig_below": int(sum(not pw[i][1] for i in rej)),
        }
    return out


def table(results):
    names = [k for k in SETTINGS if k in results]
    if len(names) == 17:
        # Table 2b lists VQAv2 human hints before GQA LLaVA hints.
        names[13], names[14] = names[14], names[13]

    def cell(k, name):
        rates = results[k]["rates"]
        if name == "best":
            name = results[k]["best"]
        if name == "lqcd_tuned" and name not in rates:
            name = "lqcd_static"
        return rates.get(name)

    rows = []
    for name in ORDER:
        vals = [cell(k, name) for k in names]
        if len(names) == 17:
            vals.append(mean(vals) if None not in vals else None)
        rows.append([name] + ["--" if x is None else f"{100 * x:.1f}" for x in vals])
    return [["policy"] + names + (["mean"] if len(names) == 17 else [])] + rows


def summary(results):
    pairs = [d["mcnemar"] for d in results.values()]
    return {
        "mean_aoa": mean(d["rates"]["aoa"] for d in results.values()),
        "mean_best": mean(d["rates"][d["best"]] for d in results.values()),
        "above": sum(a > b for a, b, p in pairs),
        "sig_above": sum(a > b and p < 0.05 for a, b, p in pairs),
        "sig_below": sum(a < b and p < 0.05 for a, b, p in pairs),
        "corrected": corrected_counts([(p, a > b) for a, b, p in pairs]),
        "bootstrap_above": sum(
            d["bootstrap"]["p"] < 0.05 and d["bootstrap"]["delta"] > 0
            for d in results.values()
        ),
        "bootstrap_below": sum(
            d["bootstrap"]["p"] < 0.05 and d["bootstrap"]["delta"] < 0
            for d in results.values()
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fresh", choices=list(SETTINGS) + ["all"],
        help="Read completed inference outputs from runs/ instead of bundled scores.",
    )
    args = ap.parse_args()
    dest = Path("results")
    if args.fresh:
        names = list(SETTINGS) if args.fresh == "all" else [args.fresh]
        groups = {k: load(RUNS / (k + ".csv"), k)[k] for k in names}
        dest = dest / "fresh" / args.fresh
    else:
        groups = load()
    results = {k: evaluate_setting(k, v) for k, v in groups.items()}
    stats = summary(results)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "table2.csv").open("w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(table(results))
    (dest / "metrics.json").write_text(
        json.dumps(
            {"options": vars(args), "summary": stats, "settings": results},
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )
    print(f"{len(groups)} settings, {sum(map(len, groups.values())):,} queries")
    print(f"AoA {stats['mean_aoa']:.1%} | Best fixed {stats['mean_best']:.1%}")
    print(
        f"{stats['above']} wins, {stats['sig_above']} significant "
        f"({stats['corrected']['holm']['sig_above']} after Holm), "
        f"{stats['sig_below']} significant losses"
    )
    print(f"Results: {dest / 'table2.csv'} and {dest / 'metrics.json'}")


if __name__ == "__main__":
    main()
