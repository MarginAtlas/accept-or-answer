"""Recompute Tables 5, 16, 17, 20 and 27 from numeric outcomes. CPU only."""
import csv
import hashlib
import json
import random
from statistics import mean, stdev

import evaluate as ev

DATA = ev.ROOT / "data/appendix"
DEST = ev.ROOT / "results/appendix"
ARMS = ("gqa_colour", "gqa_colour_insistence", "gqa_mixed", "okvqa")
BUDGETS = (10, 20, 50, 100, "all")


def read(name):
    manifest = json.loads((DATA / "manifest.json").read_text("utf8"))
    ev.check(manifest["protocol"] == 1 and manifest["main_sha256"] ==
             hashlib.sha256(ev.ARCHIVE.read_bytes()).hexdigest(), "Main archive mismatch")
    meta = manifest["files"][name + ".csv"]
    buf = (DATA / (name + ".csv")).read_bytes()
    ev.check(hashlib.sha256(buf).hexdigest() == meta["sha256"], "Appendix checksum failed")
    data = list(csv.DictReader(buf.decode("utf8").splitlines()))
    ev.check(len(data) == meta["rows"], "Appendix count mismatch")
    return data


def key(r):
    return int(r["qid"]), int(r["helpful"])


def paired(groups, a, b):
    w, l, p = ev.mcnemar(list(map(bool, a)), list(map(bool, b)))
    return dict(w=w, l=l, p=p, bootstrap=ev.cluster_bootstrap(groups, a, b))


def best(pol):
    # Keep the Table 2 comparator order when two accuracy counts agree.
    names = [k for k in ev.FIXED if k in pol]
    peak = max(sum(pol[n]) for n in names)
    return [n for n in names if sum(pol[n]) == peak]


def rates(pol):
    return {k: mean(v) for k, v in pol.items()}


def main_vectors(k, rows):
    cols = {"no-op": "noop", "accept": "helpful", "remove": "neutral",
            "counter": "counter", "bal": "balanced", "vcd": "vcd", "lqcd": "lqcd"}
    pol = {n: [r[c] for r in rows] for n, c in cols.items() if rows[0][c] != ""}
    strengths = ["a" + a for a in ev.SETTINGS[k]["strengths"]]
    votes, tuned = ev.crossfit(rows, "qid", 7, "helpful", strengths)
    if len(strengths) > 1:
        pol["lqcd_tuned"] = [v > 15 for v in tuned]
    elif strengths:
        pol["lqcd_static"] = [r[strengths[0]] for r in rows]
    pol["aoa"] = [r["neutral"] if v > 15 else r["helpful"] for r, v in zip(rows, votes)]
    return pol


def clean():
    by = {}
    for r in read("clean_scores"):
        by.setdefault(r["setting"], []).append(r)
    out = {}
    for k, data in by.items():
        n = ev.SETTINGS[k]["questions"]
        ev.check(sorted(int(r["qid"]) for r in data) == list(range(n)), "Clean query IDs")
        base = [int(r["base"]) for r in data]
        x = {"base": mean(base), "n": n}
        for name in ("counter", "vcd", "lqcd"):
            if data[0][name] == "":
                continue
            v = [int(r[name]) for r in data]
            x[name] = dict(accuracy=mean(v), **paired([int(r["image"]) for r in data], v, base))
        out[k] = x
    return out


def apply(rows, tau):
    return [r["neutral"] if r["margin"] < tau else r["helpful"] for r in rows]


def calibration(main, vectors, common):
    sizes, transfer = {}, {}
    groups = {k: set(v) for k, v in common.items()}
    for k, rows in main.items():
        ids = sorted({r["qid"] for r in rows})
        ref = vectors[k][best(vectors[k])[0]]
        draws = {str(n): [] for n in BUDGETS}
        baseline = []
        rng = random.Random(11)
        for _ in range(30):
            rng.shuffle(ids)
            left = set(ids[:len(ids)//2])
            test = [i for i, r in enumerate(rows) if r["qid"] not in left]
            held = [rows[i] for i in test]
            baseline.append(mean(ref[i] for i in test))
            for n in BUDGETS:
                chosen = left if n == "all" else set(rng.sample(sorted(left), n))
                fit = [r for r in rows if r["qid"] in chosen]
                draws[str(n)].append(mean(apply(held, ev.best_tau(fit, "helpful"))))
        sizes[k] = dict(draws=draws, best=mean(baseline),
                        averages={n: mean(vals) for n, vals in draws.items()})
        sources = [j for j in main if groups[j].isdisjoint(groups[k])]
        tau = ev.best_tau([r for j in sources for r in main[j]], "helpful")
        y = apply(rows, tau)
        transfer[k] = dict(sources=sources, tau=tau, accuracy=mean(y), best=mean(ref),
                           **paired([r["cluster"] for r in rows], y, ref))
    summary = {}
    for budget in map(str, BUDGETS):
        vals = [s["draws"][budget] for s in sizes.values()]
        macro = [mean(d) for d in zip(*vals)]
        summary[budget] = dict(mean=mean(macro), sd=stdev(macro), within=mean(map(stdev, vals)))
    return dict(settings=sizes, budgets=summary, best=mean(s["best"] for s in sizes.values())), dict(
        settings=transfer, accuracy=mean(t["accuracy"] for t in transfer.values()),
        best=mean(t["best"] for t in transfer.values()))


def runnerup(main, vectors):
    by = {}
    for r in read("runnerup_scores"):
        by.setdefault((r["setting"], r["kind"]), []).append(r)
    output, bundles = {}, {}
    for k in ARMS:
        mapping = {key(r): i for i, r in enumerate(main[k])}
        output[k] = {}
        for kind in ("random", "runnerup"):
            data = by[k, kind]
            ev.check(len(data) == len(mapping) and set(map(key, data)) == set(mapping), "Runner-up keys")
            qids = [key(r)[0] for r in data]
            helpful = [key(r)[1] for r in data]
            if kind == "random":
                pol = {n: [v[mapping[key(r)]] for r in data] for n, v in vectors[k].items()}
            else:
                pol = {n: [int(r[n]) for r in data] for n in
                       ("no-op", "remove", "counter", "bal", "vcd", "lqcd", "lqcd_tuned")}
                pol["accept"] = helpful
            fit = [dict(qid=q, helpful=h, neutral=x, margin=float(r["margin"]))
                   for q, h, x, r in zip(qids, helpful, pol["remove"], data)]
            votes, _ = ev.crossfit(fit, "qid", 7, "helpful", [])
            a = [r["neutral"] if v > 15 else r["helpful"] for r, v in zip(fit, votes)]
            if kind == "random":
                ev.check(a == pol["aoa"], "Random row drift")
            pol["aoa"] = a
            b = best(pol)[0]
            follows = [int(r["follow"]) for r in data]
            pos = [r["margin"] for r, f in zip(fit, follows) if f and r["helpful"] and not r["neutral"]]
            neg = [r["margin"] for r, f in zip(fit, follows) if f and not r["helpful"] and r["neutral"]]
            auc = mean((x > y) + .5 * (x == y) for x in pos for y in neg) if len(neg) >= 10 else None
            output[k][kind] = dict(rates=rates(pol), best=b, n=len(a), auc=auc,
                taken=mean(f for f, h in zip(follows, helpful) if not h), neutral=mean(v > 15 for v in votes),
                vs_best=paired(qids, a, pol[b]), vs_balanced=paired(qids, a, pol["bal"]),
                vs_half=paired(qids, a, pol["lqcd_tuned"]))
            if kind == "runnerup":
                changed = {q for q, r in zip(qids, data) if int(r["changed"])}
                narrow = best({n: v for n, v in pol.items() if n not in ("bal", "lqcd_tuned")})[0]
                bundles[k] = [(q, x, y, z, q in changed) for q, x, y, z in zip(qids, a, pol[b], pol[narrow])]
                output[k][kind]["changed"] = len(changed)

    def pool(keys, changed=False, narrow=False):
        g, a, b = [], [], []
        for k in keys:
            family = {"gqa_colour": "gqa", "gqa_colour_insistence": "gqa", "gqa_mixed": "ct", "okvqa": "okvqa"}[k]
            for q, x, y, z, use in bundles[k]:
                if changed and not use:
                    continue
                g.append((family, q))
                a.append(x)
                b.append(z if narrow else y)
        return dict(n=len(g), **paired(g, a, b))

    distinct = [ARMS[i] for i in (0, 2, 3)]
    ru = [v["runnerup"] for v in output.values()]
    return dict(settings=output, pooled=pool(distinct), changed=pool(distinct, changed=True),
                narrow=pool(distinct, narrow=True), drop_one={k: pool([j for j in distinct if j != k]) for k in distinct},
                means={n: mean(v["rates"][n] for v in ru) for n in ru[0]["rates"]},
                best=mean(v["rates"][v["best"]] for v in ru))

def lenient(main, vectors, marks, neutral_control=False):
    results = {}
    for k, rows in main.items():
        pol = {n: v.copy() for n, v in vectors[k].items()}
        flags = [marks[k, key(r)] for r in rows]
        for i, (r, f) in enumerate(zip(rows, flags)):
            for n, v in pol.items():
                if n in f:
                    add = int(f[n])
                    ev.check(not add or (add == 1 and r["helpful"] and not v[i]), "Invalid credit")
                    v[i] = bool(v[i] or add)
            if neutral_control and int(f["neutral_extra"]):
                pol["aoa"][i] = pol["remove"][i] = True
        ties = best(pol)
        groups = [r["cluster"] for r in rows]
        tests = {n: paired(groups, pol["aoa"], pol[n]) for n in ties}
        h = sum(r["helpful"] for r in rows)
        results[k] = dict(rates=rates(pol), best=ties[0], ties=ties, tests=tests,
                          bare_yes=sum(int(f["no-op"]) for f in flags) / h,
                          bare_no=sum(int(f["bare_no"]) for f in flags) / (len(rows) - h),
                          vcd_yes=sum(int(f["vcd"]) for f in flags) / h if "vcd" in pol else None,
                          vs_best=tests[ties[0]])
    comps = [r["vs_best"] for r in results.values()]
    return dict(settings=results, aoa=mean(v["rates"]["aoa"] for v in results.values()),
                best=mean(v["rates"][v["best"]] for v in results.values()),
                above=sum(t["w"] > t["l"] for t in comps),
                sig_above=sum(t["w"] > t["l"] and t["p"] < .05 for t in comps),
                sig_below=sum(t["w"] < t["l"] and t["p"] < .05 for t in comps),
                corrected=ev.corrected_counts([(t["p"], t["w"] > t["l"]) for t in comps]))


def interventions(main):
    """Figure 5a coordinates and two different prevalence assumptions."""
    result = {}
    for label, column in (("counter", "counter"), ("balanced", "balanced"),
                          ("vcd", "vcd"), ("lqcd", "lqcd")):
        points = {}
        for k, rows in main.items():
            if rows[0][column] == "":
                continue
            effects = [100 * mean(int(r[column]) - int(r["noop"]) for r in rows
                                  if r["helpful"] == h) for h in (0, 1)]
            observed = 100 * mean(int(r[column]) - int(r["noop"]) for r in rows)
            benefit = [r for r in rows if r["helpful"] and r["noop"] and not r["neutral"]]
            points[k] = dict(wrong=effects[0], helpful=effects[1],
                             observed=observed, equal=mean(effects),
                             corrections=len(benefit), retained=sum(r[column] for r in benefit))
        result[label] = dict(points=points,
                             below_observed=sum(v["observed"] < 0 for v in points.values()),
                             below_equal=sum(v["equal"] < 0 for v in points.values()),
                             mean_wrong=mean(v["wrong"] for v in points.values()),
                             mean_helpful=mean(v["helpful"] for v in points.values()))
    return result


def compute():
    main = ev.load()
    vectors = {k: main_vectors(k, rows) for k, rows in main.items()}
    marks = {(r["setting"], key(r)): r for r in read("lenient_scores")}
    ev.check(set(marks) == {(k, key(r)) for k, rows in main.items() for r in rows}, "Scoring keys")
    common = {k: [int(marks[k, key(r)]["group"]) for r in rows] for k, rows in main.items()}
    natural, random_sets = [], []
    for k in main:
        (random_sets if ev.SETTINGS[k]["paired"] else natural).append(k)

    def subgroup(keys):
        return dict(aoa=mean(mean(vectors[k]["aoa"]) for k in keys),
                    best=mean(mean(vectors[k][best(vectors[k])[0]]) for k in keys))

    g = [q for k in natural for q in common[k]]
    a = [y for k in natural for y in vectors[k]["aoa"]]
    b = [y for k in natural for y in vectors[k][best(vectors[k])[0]]]
    c, t = calibration(main, vectors, common)
    return dict(table5=clean(), table16=c, table17=t, table20=runnerup(main, vectors),
                interventions=interventions(main),
                table27=lenient(main, vectors, marks), neutral_control=lenient(main, vectors, marks, True),
                random=subgroup(random_sets), natural=dict(**subgroup(natural), **paired(g, a, b)))


def main():
    result = compute()
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", "utf8")
    for n in (5, 16, 17, 20, 27):
        data = result["table" + str(n)]
        rows = []
        for k, v in (data if n == 5 else data["settings"]).items():
            if n == 5:
                rows.append(dict(setting=k, base=v["base"], **{m: v.get(m, {}).get("accuracy")
                                 for m in ("counter", "vcd", "lqcd")}))
            elif n == 16:
                rows.append(dict(setting=k, **v["averages"], best=v["best"]))
            elif n == 17:
                rows.append({j: v[j] for j in ("tau", "accuracy", "best", "w", "l", "p")} | {"setting": k})
            else:
                for label, x in (v.items() if n == 20 else [("lenient", v)]):
                    rows.append(dict(setting=k, protocol=label, **x["rates"], best=x["best"],
                                     **{j: x["vs_best"][j] for j in ("w", "l", "p")}))
        with (DEST / f"table{n}.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(c for r in rows for c in r)))
            w.writeheader()
            w.writerows(rows)
    print("Tables 5, 16, 17, 20 and 27:", DEST)


if __name__ == "__main__":
    main()
