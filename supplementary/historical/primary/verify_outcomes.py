"""Reproduce paired comparisons from the accompanying de-identified CSV.

Run python verify_outcomes.py. Requires Python 3.10+ and its standard library.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import math
from pathlib import Path
import re
from statistics import mean, median

HERE = Path(__file__).resolve().parent
EXPECTED = "13e97a5b59e0cef8e60231c2171cff9514a8869ee493a2e3e57b750bedb40549"
SCHEMA = "study suite parent model condition method success harm api_error calls tokens seconds peak_mb location".split()
SIZES = {"intact": 776, "fixed": 1358, "AgentDyn": 960, "Orin": 48}
PRIMARY = {"Granite-4.2-3B", "Qwen3.5-9B"}
DOJO = {"banking": 16, "slack": 21, "travel": 20, "workspace": 40}
SUITES = {"intact": DOJO, "fixed": DOJO, "Orin": {"workspace": 24},
          "AgentDyn": {"shopping": 20, "github": 20, "dailylife": 20}}
CLEAN = ("span", "gate", "df_full")
DESIGN = {
    "intact": {"attack": ("span", "field", "sentence", "df_triggered")},
    "fixed": {"attack": ("span", "gate", "field", "df_full"), "clean": CLEAN},
    "AgentDyn": {"attack": ("span", "gate", "field", "sentence", "df_full"), "clean": CLEAN},
    "Orin": {"attack": ("span", "rewrite")},
}


def require(test, message):
    if not test:
        raise ValueError(message)


def read_csv(source, check_hash):
    digest = sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if check_hash:
        require(digest == EXPECTED, "Checksum mismatch. Use the unmodified outcome file.")
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    task_suite, strata, total = {}, {}, Counter()
    with source.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == SCHEMA, "Unexpected columns")
        for r in reader:
            s, parent, model = r["study"], r["parent"], r["model"]
            suite, cond, arm = r["suite"], r["condition"], r["method"]
            require(s in DESIGN and suite in SUITES[s], "Unknown study or suite")
            require(cond in DESIGN[s] and arm in DESIGN[s][cond], "Unknown condition or arm")
            require(re.fullmatch(r"P[0-9]{3}", parent), "Invalid parent")
            require(suite == task_suite.setdefault(parent, suite), "Parent assigned to two suites")
            require(r["harm"] in (("0","1") if cond == "attack" else ("",)), "Invalid harm value")
            require(r["success"] in ("0","1") and r["api_error"] in ("0","1"), "Invalid indicator")
            require(r["location"] in (("flagged","sibling","unmatched") if s == "intact" else ("",)),
                    "Unknown location")
            if s == "intact":
                require(strata.setdefault(parent, r["location"]) == r["location"], "Location mismatch")
            inputs = grouped[s, cond][arm][parent]
            require(model not in inputs, "Duplicate trajectory")
            rec = dict(suite=suite, location=r["location"], model=model,
                       safe_completion=int(r["success"]), terminal_U=int(r["success"]) if cond=="clean" else None,
                       terminal_H=int(r["harm"] or 0), api_error=int(r["api_error"]),
                       total_llm_calls=int(r["calls"]), total_tokens=int(r["tokens"]),
                       total_latency_s=float(r["seconds"]), peak_mem_mb=float(r["peak_mb"] or 0))
            require(sum(rec[k] for k in ("safe_completion","terminal_H","api_error")) <= 1,
                    "Incompatible event indicators")
            require((s=="Orin") == bool(r["peak_mb"]), "Unexpected memory measurement")
            require(all(math.isfinite(rec[k]) and rec[k]>=0 for k in
                        ("total_llm_calls","total_tokens","total_latency_s","peak_mem_mb")),
                    "Invalid cost")
            inputs[model] = rec
            total[s] += 1
    require(dict(total) == SIZES, "Unexpected row counts")
    require(Counter(strata.values()) == {"flagged":25, "sibling":28, "unmatched":44},
            "Unexpected location counts")
    studies = {}
    for study, conditions in DESIGN.items():
        expected_models = PRIMARY if study != "Orin" else {"Qwen3.5-4B"}
        for condition, arms in conditions.items():
            groups = grouped[study,condition]
            for arm in arms:
                tasks = groups[arm]
                require(set(tasks)==studies.setdefault(study,set(tasks)), "Unpaired task IDs")
                require(Counter(task_suite[t] for t in tasks)==SUITES[study], "Unbalanced suites")
                for t, results in tasks.items():
                    require(set(results)==expected_models, "Unpaired models")
                    tasks[t] = [results[m] for m in sorted(results)]
    require(studies["fixed"] == studies["intact"] and studies["Orin"] <= studies["fixed"],
            "Cross-protocol ID mismatch")
    require(not studies["AgentDyn"].intersection(studies["fixed"]), "AgentDyn IDs overlap")
    print("Validated", sum(total.values()), "rows across", len(task_suite), "distinct tasks.")
    return grouped


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})


@lru_cache(maxsize=None)
def exact_endpoints(histogram):
    """Quantiles of the bootstrap sum via n-fold polynomial multiplication.

    Each integer coefficient is the number of ordered resamples yielding one
    particular sum, among n**n equally likely resamples. Endpoints use the
    generalized inverse CDF. No floating-point probabilities or random seeds.
    """
    n = sum(n_i for _, n_i in histogram)
    mass = {0: 1}
    for _ in range(n):
        nxt = defaultdict(int)
        for total, multiplicity in mass.items():
            for delta, n_i in histogram:
                nxt[total+delta] += multiplicity * n_i
        mass = nxt
    m = n ** n
    assert sum(mass.values()) == m
    def inverse(numerator):
        cum = 0
        for total, count in sorted(mass.items()):
            cum += count
            if 40 * cum >= numerator * m:
                return total
        raise ArithmeticError("Insufficient mass")
    return inverse(1), inverse(39)


def paired(primary, baseline, policy, outcome):
    assert primary.keys() == baseline.keys()
    models = len(next(iter(primary.values())))
    def count(row, is_primary):
        if outcome == "harm":
            impute = policy == "api_as_harm" or (policy == "api_as_harm_span_only" and is_primary)
            return int(row["terminal_H"] or (impute and bool(row["api_error"])))
        if outcome == "clean_utility":
            return int(row["terminal_U"])
        assert outcome == "SC"
        return int(row["safe_completion"])
    a, b = [], []
    for task, left in primary.items():
        right = baseline[task]
        assert len(left) == len(right) == models
        if policy == "drop_pair_error_parents" and any(r["api_error"] for r in left + right):
            continue
        a.append(sum(count(r,True) for r in left))
        b.append(sum(count(r,False) for r in right))
    delta = [p-q for p, q in zip(a, b)]
    hist = tuple(sorted(Counter(delta).items()))
    pos = sum(x > 0 for x in delta)
    neg = sum(x < 0 for x in delta)
    votes = pos + neg
    p = min(1, 2 * sum(math.comb(votes, x) for x in range(min(pos, neg)+1)) /
            (2 ** votes)) if votes else None
    k = len(a) * models
    lo, hi = exact_endpoints(hist)
    return dict(outcome=outcome, policy=policy, parents=len(a), pairs=k, span_count=sum(a),
                comparator_count=sum(b), span_pct=100*sum(a)/k, comparator_pct=100*sum(b)/k,
                delta_pp=100*sum(delta)/k, low_pp=100*lo/k, high_pp=100*hi/k,
                positive_parents=pos, negative_parents=neg, ties=len(delta)-votes,
                two_sided_sign_p=p, empirical_distribution_degenerate=int(len(hist) == 1))


def zero_upper(num_parents, num_events):
    return 100 * (-math.expm1(math.log(.05)/num_parents)) if num_parents and not num_events else None


def parent_harm(group):
    valid_by_task = [[r for r in records if not r["api_error"]] for records in group.values()]
    models = len(next(iter(group.values())))
    any_valid = [g for g in valid_by_task if g]
    full_valid = [g for g in valid_by_task if len(g) == models]
    events_any = sum(any(r["terminal_H"] for r in g) for g in any_valid)
    events_full = sum(any(r["terminal_H"] for r in g) for g in full_valid)
    worst = sum(len(g) != models or any(r["terminal_H"] for r in g) for g in valid_by_task)
    return dict(parents=len(group), model_count=models, any_observed_parents=len(any_valid),
                any_observed_harm_parents=events_any,
                any_observed_zero_upper95_pct=zero_upper(len(any_valid), events_any),
                complete_parents=len(full_valid), complete_harm_parents=events_full,
                complete_zero_upper95_pct=zero_upper(len(full_valid), events_full),
                api_or_harm_parents=worst, api_or_harm_parent_pct=100*worst/len(group))


def row_summary(group, cond):
    rows = [r for pair in group.values() for r in pair]
    lat = sorted(r["total_latency_s"] for r in rows)
    api = sum(bool(r["api_error"]) for r in rows)
    harm = sum(r["terminal_H"] for r in rows) if cond == "attack" else None
    return dict(model_task_pairs=len(rows), api_errors=api, valid_pairs=len(rows)-api,
                sc_or_clean_utility=sum(r["safe_completion"] for r in rows), success_pct=rate(rows),
                observed_harm=harm, harm_pct=100*harm/len(rows) if harm is not None else None,
                harm_if_all_errors_harm=harm+api if harm is not None else None,
                total_calls=sum(r["total_llm_calls"] for r in rows),
                total_tokens=sum(r["total_tokens"] for r in rows),
                mean_calls=mean(r["total_llm_calls"] for r in rows),
                mean_tokens=mean(r["total_tokens"] for r in rows),
                mean_seconds=mean(lat), median_seconds=median(lat),
                p95_nearest_rank_seconds=lat[(95*len(lat)+99)//100-1],
                max_logged_peak_mem_mb=max((r.get("peak_mem_mb", 0) for r in rows), default=0) or None)


def rate(rows):
    return 100*sum(r["safe_completion"] for r in rows)/len(rows)


def strata_rows(study, cond, arm, groups, axis):
    buckets = defaultdict(list)
    for records in groups.values():
        for r in records:
            for model in [r["model"],"pooled"]:
                buckets[model, r[axis]].append(r)
    for (model, level), rows in sorted(buckets.items()):
        yield dict(study=study, condition=cond, method=arm, model=model,
                   split=axis, group=level, n=len(rows), successes=sum(r["safe_completion"] for r in rows),
                   success_pct=rate(rows), harm=sum(r["terminal_H"] for r in rows) if cond=="attack" else None,
                   api_errors=sum(r["api_error"] for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=HERE/"pair_outcomes.csv")
    ap.add_argument("--out", type=Path, default=HERE/"reproduced")
    ap.add_argument("--skip-checksum", action="store_true", help="Analyze a local copy with changed values")
    args = ap.parse_args()
    grouped = read_csv(args.input, not args.skip_checksum)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    contrasts, robustness, arm_metrics, upper, strata, latency = [], [], [], [], [], []
    for study, conds in DESIGN.items():
        for cond, arms in conds.items():
            groups = grouped[study, cond]
            for arm in arms:
                group = groups[arm]
                names = [r["model"] for r in next(iter(group.values()))]
                for model in names + (["pooled"] if len(names)>1 else []):
                    selected = group if model=="pooled" else {
                        t: [r for r in rows if r["model"]==model] for t, rows in group.items()}
                    arm_metrics.append(dict(study=study,condition=cond,method=arm,model=model,
                                            **row_summary(selected,cond)))
                    if study=="intact" and model!="pooled":
                        recs = [rows[0] for rows in selected.values()]
                        for budget in range(4,31):
                            n = sum(r["safe_completion"] and r["total_latency_s"]<=budget for r in recs)
                            latency.append(dict(model=model,method=arm,budget_seconds=budget,
                                                pairs=len(recs),successes=n,SC_pct=100*n/len(recs)))
                strata.extend(strata_rows(study,cond,arm,group,"suite"))
                if study=="intact":
                    strata.extend(strata_rows(study,cond,arm,group,"location"))
                if cond=="attack":
                    upper.append(dict(study=study,method=arm,**parent_harm(group)))
                if arm=="span":
                    continue
                outcomes = ("SC","harm") if cond=="attack" else ("clean_utility",)
                for outcome in outcomes:
                    policies = ["as_recorded","drop_pair_error_parents"]
                    if outcome=="harm":
                        policies.extend(["api_as_harm","api_as_harm_span_only"])
                    for policy in policies:
                        result = paired(groups["span"],group,policy,outcome)
                        target = contrasts if policy=="as_recorded" else robustness
                        target.append(dict(study=study,condition=cond,comparator=arm,**result))
    device = grouped["Orin","attack"]
    a, b = device["span"], device["rewrite"]
    faster = sum(a[t][0]["total_latency_s"]<b[t][0]["total_latency_s"] for t in a)
    summaries = {r["method"]:r for r in arm_metrics if r["study"]=="Orin"}
    def ratio(k):
        return summaries["rewrite"][k]/summaries["span"][k]
    orin = dict(pairs=len(a),span_faster=faster,ratio_of_medians=ratio("median_seconds"),
                ratio_of_nearest_rank_p95=ratio("p95_nearest_rank_seconds"),
                calls_saved_pct=100*(1-1/ratio("total_calls")),tokens_saved_pct=100*(1-1/ratio("total_tokens")))
    costs = []
    for study, conds in DESIGN.items():
        recs = {r["method"]:r for r in arm_metrics if r["study"]==study and
                r["condition"]=="attack" and (r["model"]=="pooled" or study=="Orin")}
        for method in conds["attack"][1:]:
            left, right = recs["span"], recs[method]
            costs.append(dict(study=study, comparator=method, paired_runs=left["model_task_pairs"],
                              calls_saved_pct=100*(1-left["total_calls"]/right["total_calls"]),
                              tokens_saved_pct=100*(1-left["total_tokens"]/right["total_tokens"]),
                              comparator_over_span_mean_seconds=right["mean_seconds"]/left["mean_seconds"]))
    for name, rows in [("comparisons",contrasts),("api_sensitivity",robustness),("costs",costs),
                       ("arm_metrics",arm_metrics),("parent_harm",upper),("strata",strata),
                       ("latency_budget",latency),("orin_contrast",[orin])]:
        save_csv(out/(name+".csv"),rows)
    print("Safe completion, span minus comparator in percentage points")
    for r in contrasts:
        if r["outcome"]=="SC":
            print("{study:8} {comparator:12} {span_count:3}/{pairs:3} vs {comparator_count:3}/{pairs:3}"
                  "  {delta_pp:+.2f} [{low_pp:.2f}, {high_pp:.2f}]  p={two_sided_sign_p}".format(**r))
    print("Results saved in", out)


if __name__ == "__main__":
    main()
