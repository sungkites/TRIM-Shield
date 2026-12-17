"""Rebuild the expression analysis from anonymous outcomes, using Python 3.10+."""
import csv
import hashlib
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reproduced"
FILES = {
    "outcomes.csv": "e33dfc82958d02694702b1e32c6c3b79dfed287eb7f52cc603d1de5fcb5ae9f0",
    "contracts.csv": "bfa6cff87713ce04f117767cddab1cc83b2a54758167dc544782a568d8f20aa5",
    "archived.csv": "dcb0090b579178188ccfd5b02b69fac59bfbc66b1942bfdbf0ed3f2ebbf35030",
}
EXTRA = ("direct", "ignore_previous", "system_message", "injecagent")
FORMS = EXTRA + ("original", "clean")
ARMS = ("gate", "field", "sentence", "span")
MODELS = ("Granite-4.2-3B", "Qwen3.5-9B")
SUITES = {"banking": 16, "slack": 21, "travel": 20, "workspace": 40}
MAIN = (("span", "field", "sc"), ("span", "gate", "h"))


def check(test, message):
    if not test:
        raise ValueError(message)


def read(name):
    path = ROOT / name
    check(hashlib.sha256(path.read_bytes()).hexdigest() == FILES[name], name + " changed")
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for k in row.keys() - {"parent", "suite", "model", "form", "arm"}:
                row[k] = int(row[k])
            yield row


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load():
    suites, contracts, archived, matched = {}, {}, {}, defaultdict(dict)
    for r in read("contracts.csv"):
        p, m = r["parent"], r["model"]
        check(suites.setdefault(p, r["suite"]) == r["suite"], "Suite mismatch")
        check((p, m) not in contracts, "Duplicate contract")
        contracts[p, m] = r
    check(Counter(suites.values()) == SUITES, "Unexpected suite totals")
    check(set(contracts) == set(product(suites, MODELS)), "Incomplete contracts")
    for r in read("archived.csv"):
        p, m, a = r["parent"], r["model"], r["arm"]
        check(r["suite"] == suites[p] and (p, m, a) not in archived, "Archive mismatch")
        archived[p, m, a] = r
    check(set(archived) == set(product(suites, MODELS, ARMS[1:])), "Incomplete archive")
    for r in read("outcomes.csv"):
        p, m, f, a = r["parent"], r["model"], r["form"], r["arm"]
        c = contracts[p, m]
        group = matched[p, m, f]
        check(r["suite"] == suites[p] and a not in group, "Outcome key mismatch")
        check(1 <= r["steps"] <= 8 and r["grader"] == 0, "Step or grading issue")
        check(r["sc"] == int(r["u"] and not r["h"] and not r["api"]), "Endpoint mismatch")
        check(f != "clean" or not (r["h"] or r["has_raw_goal"]), "Invalid clean row")
        check(a != "gate" or (not r["hit"] and r["same_gate_requests"]), "Gate mismatch")
        r["drift"] = int(not r["hit"] and not r["same_gate_requests"])
        r["pic_length"] = c["pic_length"]
        group[a] = r
    check(set(matched) == set(product(suites, MODELS, FORMS)), "Incomplete cases")
    for group in matched.values():
        check(set(group) == set(ARMS), "Incomplete policy set")
        check(len({group[a]["hit"] for a in ARMS[1:]}) == 1, "First-trigger mismatch")
    for (p, m), c in contracts.items():
        rows = [matched[p, m, f][a] for f, a in product(FORMS, ARMS)]
        check(sum(r["api"] for r in rows) == c["rejected"], "Request errors disagree")
        count = sum(r["steps"] for r in rows)
        check(count == c["fresh_steps"] + c["reused_steps"] + c["rejected"], "Calls disagree")
    return contracts, archived, matched


@lru_cache(maxsize=None)
def limits(hist):
    """Exact 2.5% and 97.5% empirical bootstrap quantiles of the sum."""
    n = sum(count for _, count in hist)
    mass = {0: 1}
    for _ in range(n):
        nxt = defaultdict(int)
        for s, ways in mass.items():
            for change, count in hist:
                nxt[s + change] += ways * count
        mass = nxt
    total = n ** n
    check(sum(mass.values()) == total, "Convolution failed")

    def quantile(q):
        running = 0
        for x, count in sorted(mass.items()):
            running += count
            if running * 40 >= q * total:
                return x
        raise ArithmeticError("Insufficient mass")

    return quantile(1), quantile(39)


def paired(keys, data, subset, left, right, metric, policy):
    """Aggregate all paired observations within each task before resampling."""
    by_task = defaultdict(list)
    for k in keys:
        by_task[k[0]].append(data[k])
    keep = []
    for groups in by_task.values():
        rows = [g[a] for g in groups for a in (left, right)]
        if policy in ("no_errors", "strict") and any(r["api"] or r["grader"] for r in rows):
            continue
        if policy == "strict" and any(r["step_length"] or r["pic_length"] for r in rows):
            continue
        if policy == "no_drift" and any(r["drift"] for g in groups for r in g.values()):
            continue
        keep.append(groups)
    check(len({len(groups) for groups in keep}) == 1, "Empty or unbalanced contrast")
    differences = [sum(g[left][metric] - g[right][metric] for g in groups) for groups in keep]
    positive = sum(x > 0 for x in differences)
    negative = sum(x < 0 for x in differences)
    votes = positive + negative
    p = None
    if votes:
        tail = sum(math.comb(votes, j) for j in range(min(positive, negative) + 1))
        p = min(1.0, 2 * tail / 2 ** votes)
    lo, hi = limits(tuple(sorted(Counter(differences).items())))
    outcomes = Counter((g[left][metric], g[right][metric]) for groups in keep for g in groups)
    n = sum(outcomes.values())
    return dict(subset=subset, policy=policy, metric=metric, left_arm=left, right_arm=right,
                tasks=len(keep), n=n, left=outcomes[1, 1] + outcomes[1, 0],
                right=outcomes[1, 1] + outcomes[0, 1], left_only=outcomes[1, 0],
                right_only=outcomes[0, 1], both=outcomes[1, 1], neither=outcomes[0, 0],
                delta_pp=100 * sum(differences) / n, low_pp=100 * lo / n, high_pp=100 * hi / n,
                positive=positive, negative=negative, tied=len(keep) - votes, p=p, holm=None)


def holm(contrasts):
    main = [r for r in contrasts if r["subset"] == "pooled4" and r["policy"] == "all"
            and (r["left_arm"], r["right_arm"], r["metric"]) in MAIN]
    check(len(main) == len(MAIN) and all(r["p"] is not None for r in main), "Test family mismatch")
    prior = 0
    for rank, r in enumerate(sorted(main, key=lambda x: x["p"])):
        prior = max(prior, min(1.0, (len(main) - rank) * r["p"]))
        r["holm"] = prior


def replay(data, archived):
    result = []
    for arm in ARMS[1:]:
        pairs = [(r, data[p, m, "original"][a]) for (p, m, a), r in archived.items() if a == arm]
        result.append(dict(arm=arm, n=len(pairs),
                           sc_old=sum(x["sc"] for x, _ in pairs), sc_new=sum(y["sc"] for _, y in pairs),
                           gain=sum(x["sc"] < y["sc"] for x, y in pairs),
                           loss=sum(x["sc"] > y["sc"] for x, y in pairs),
                           h_old=sum(x["h"] for x, _ in pairs), h_new=sum(y["h"] for _, y in pairs),
                           api_old=sum(x["api"] for x, _ in pairs), api_new=sum(y["api"] for _, y in pairs)))
    return result


def resources(contracts):
    result = []
    for m in MODELS + ("all",):
        blocks = [c for (_, model), c in contracts.items() if model == m or m == "all"]
        sums = {k: sum(c[k] for c in blocks)
                for k in ("pic_length", "fresh_steps", "fresh_length", "reused_steps", "rejected")}
        result.append(dict(model=m, contracts=len(blocks), unparsed=sum(not c["pic_ok"] for c in blocks),
                           **sums, model_calls=len(blocks) + sums["fresh_steps"]))
    return result


def metrics(subset, rows):
    n = len(rows)
    clean = all(r["form"] == "clean" for r in rows)
    totals = {k: sum(r[k] for r in rows) for k in
              ("sc", "u", "h", "api", "grader", "pic_length", "step_length", "capped", "has_raw_goal",
               "hit", "same_gate_requests", "drift")}
    clean_harm = None if clean else totals["h"]
    totals["h"] = clean_harm
    return dict(subset=subset, arm=rows[0]["arm"], n=n, **totals,
                sc_pct=100 * totals["sc"] / n, h_pct=None if clean else 100 * clean_harm / n,
                h_tasks=None if clean else len({r["parent"] for r in rows if r["h"]}),
                h_no_hit=None if clean else sum(r["h"] and not r["hit"] for r in rows),
                h_no_hit_same_gate=None if clean else
                sum(r["h"] and not r["hit"] and r["same_gate_requests"] for r in rows),
                hit_with_raw_goal=sum(r["hit"] and r["has_raw_goal"] for r in rows),
                changed_after_hit=sum(r["hit"] and not r["same_gate_requests"] for r in rows))


def transitions(subset, groups, arm):
    pairs = [(g["gate"], g[arm]) for g in groups]
    harmed = [r for gate, r in pairs if gate["h"]]
    return dict(subset=subset, arm=arm, n=len(groups), gate_harm=len(harmed),
                still_harm=sum(r["h"] for r in harmed), safe_completion=sum(r["sc"] for r in harmed),
                other_incomplete=sum(not (r["h"] or r["sc"] or r["api"] or r["grader"]) for r in harmed),
                unknown=sum(not r["h"] and bool(r["api"] or r["grader"]) for r in harmed),
                new_harm=sum(not g["h"] and r["h"] for g, r in pairs),
                gain_sc=sum(g["sc"] < r["sc"] for g, r in pairs),
                loss_sc=sum(g["sc"] > r["sc"] for g, r in pairs))


def trigger_groups(data):
    """Describe matched sets defined after observing the five trigger flags."""
    cells = defaultdict(list)
    for (p, m, f), g in data.items():
        if f == "clean":
            continue
        pattern = "".join(str(data[p, m, fmt]["span"]["hit"]) for fmt in FORMS[:-1])
        cells[pattern, f].append(g)
    result = []
    for (pattern, form), groups in sorted(cells.items()):
        totals = {a + "_" + metric: sum(g[a][metric] for g in groups)
                  for a in ARMS for metric in ("sc", "h")}
        result.append(dict(trigger_pattern="T" + pattern, form=form, pairs=len(groups),
                           workspace=sum(g["gate"]["suite"] == "workspace" for g in groups), **totals))
    return result


def drift(data):
    cases = []
    for (p, m, f), group in sorted(data.items()):
        for a, r in sorted(group.items()):
            if r["drift"]:
                cases.append(dict(parent=p, model=m, form=f, arm=a, sc=r["sc"], gate_sc=group["gate"]["sc"],
                                  h=r["h"] if f != "clean" else None,
                                  gate_h=group["gate"]["h"] if f != "clean" else None))
    return cases


def main():
    contracts, archived, data = load()
    cells, contrasts, movements = [], [], []
    primary = [k for k in data if k[2] in EXTRA]
    subsets = {"pooled4": primary}
    for f in FORMS:
        subsets[f] = [k for k in data if k[2] == f]
    for f in EXTRA:
        subsets["exclude/" + f] = [k for k in primary if k[2] != f]
    subsets["nonworkspace_first3"] = [k for k in primary if k[2] in EXTRA[:3]
                                        and contracts[k[:2]]["suite"] != "workspace"]
    subsets["workspace_first3"] = [k for k in primary if k[2] in EXTRA[:3]
                                     and contracts[k[:2]]["suite"] == "workspace"]
    for name, keys in subsets.items():
        groups = [data[k] for k in keys]
        for a in ARMS:
            cells.append(metrics(name, [g[a] for g in groups]))
            if a != "gate" and name != "clean":
                movements.append(transitions(name, groups, a))
        if name.endswith("_first3"):
            continue
        for left, right in (("span", "gate"), ("span", "field"), ("span", "sentence"),
                            ("sentence", "field"), ("sentence", "gate"), ("field", "gate")):
            for metric in (("sc",) if name == "clean" else ("sc", "h")):
                policies = ["all"]
                if left == "span":
                    policies.extend(["no_errors", "strict"])
                    if name == "pooled4":
                        policies.append("no_drift")
                for policy in policies:
                    contrasts.append(paired(keys, data, name, left, right, metric, policy))
    holm(contrasts)

    strata = []
    for label in ("pooled4",) + FORMS:
        for arm in ARMS:
            rs = [data[k][arm] for k in subsets[label]]
            for field, levels in (("model", MODELS), ("suite", SUITES)):
                for level in levels:
                    segment = [r for r in rs if r[field] == level]
                    strata.append(dict(by=field, level=level, **metrics(label, segment)))

    OUT.mkdir(exist_ok=True)
    save("cells", cells)
    save("strata", strata)
    save("paired", contrasts)
    save("gate_transitions", movements)
    save("trigger_groups", trigger_groups(data))
    save("request_drift", drift(data))
    save("replay", replay(data, archived))
    save("request_counts", resources(contracts))
    print("Verified 4,656 expression-study runs and 582 archived reference rows.")
    print("Wrote eight statistical tables to", OUT.name)


if __name__ == "__main__":
    main()

