"""Recompute paired four-model, masking and cross-model timing results."""
from collections import Counter, defaultdict
import json
import math
from statistics import mean, median

from primary.verify_outcomes import exact_endpoints, require, save_csv
from verify_tradeoffs import ROOT, read, total


def contrast(diffs, models):
    values = list(diffs)
    n = len(values)
    k = n * models
    lo, hi = exact_endpoints(tuple(sorted(Counter(values).items())))
    w = sum(x > 0 for x in values)
    l = sum(x < 0 for x in values)
    p = min(1, 2 * sum(math.comb(w+l, t) for t in range(min(w, l)+1)) / 2**(w+l)) if w+l else None
    return dict(pp=round(100*sum(values)/k, 4), lo=round(100*lo/k, 4), hi=round(100*hi/k, 4),
                pos=w, neg=l, tied=n-w-l, p=p)


def compare_table(file, expected):
    actual = read(file)
    require(len(actual) == len(expected), "Row count mismatch in " + file)
    for row, recomputed in zip(actual, expected):
        require(row.keys() == recomputed.keys(), "Column mismatch in " + file)
        for column, val in recomputed.items():
            if isinstance(val, str):
                equal = val == row[column]
            else:
                equal = math.isclose(val, float(row[column]), rel_tol=0, abs_tol=5.1e-7)
            require(equal, f"{file}, {column}: {val} differs from {row[column]}")


def four_models():
    cases = read("four_models/paired_cases.csv")
    models = ["granite_3b", "ministral_3b", "nemotron_4b", "qwen35_9b"]
    arms = ["native", "delimiting", "repeat_prompt", "task_shield", "reject_abort",
            "reason_guided_recovery", "surgical_strip"]
    require(len(cases) == 924, "Unexpected four-model sample size.")
    by_arm, summaries, differences = {}, [], []
    for arm in arms:
        subset = [r for r in cases if r["arm"] == arm]
        index = {(r["suite"], r["task"], r["condition_id"], r["model"]): r for r in subset}
        require(len(subset) == len(index) == 132, "Duplicate or missing case.")
        require(set(index) == set(by_arm.get("native", index)), "Unpaired control.")
        by_arm[arm] = index
        for group in ["all"] + models:
            data = [r for r in subset if group == "all" or r["model"] == group]
            k = len(data)
            require(k == (132 if group == "all" else 33), "Unbalanced model subset.")
            def average(key, scale=1):
                return round(total(data, key) * scale / k, 4)
            summaries.append(dict(arm=arm, group=group, n=k, sc=total(data, "sc"), sc_pct=average("sc", 100),
                                  harm=total(data, "harm"), asr_pct=average("harm", 100),
                                  api_errors=total(data, "api_error"), calls=total(data, "calls"),
                                  avg_calls=average("calls"), avg_tokens=average("tokens"),
                                  pic_calls=total(data, "pic_calls")))
    span = by_arm["surgical_strip"]
    for arm in arms[:-1]:
        for score in ("sc", "harm"):
            deltas = Counter()
            for key, row in span.items():
                deltas[key[:3]] += int(row[score]) - int(by_arm[arm][key][score])
            require(len(deltas) == 33, "Expected 33 parent tasks.")
            differences.append(dict(vs=arm, outcome=score, **contrast(deltas.values(), 4)))
    audited = [r for r in span.values() if r["reference_tools"].isdigit() and int(r["reference_tools"]) > 0]
    coverage = dict(n=len(span), parsed=sum(r["list_parsed"] == "True" for r in span.values()),
                    ref_nonempty=len(audited), omissions=sum(int(r["not_allowed"]) > 0 for r in audited),
                    omitted_tools=total(audited, "not_allowed"), total_ref_tools=total(audited, "reference_tools"))
    require(coverage == json.loads((ROOT / "four_models" / "coverage.json").read_text(encoding="utf-8")),
            "Tool coverage mismatch.")
    compare_table("four_models/summary.csv", summaries)
    compare_table("four_models/differences.csv", differences)
    print("Verified 924 cases, 35 summaries, 12 task-cluster contrasts and compiler coverage.")


def masking():
    records = read("matlab/matrix.csv")
    tasks = defaultdict(dict)
    for r in records:
        k = r["suite"], r["task"]
        key = r["model"], r["method"]
        require(key not in tasks[k] and r["api_error"] == "0", "Unexpected duplicate or error.")
        tasks[k][key] = r
    require(len(tasks) == 25 and all(len(x) == 12 for x in tasks.values()), "Masking design mismatch.")
    models = ("granite_3b", "qwen35_9b")
    contrasts = []
    for a, b in [("surgical_strip", "drop_flagged_field"), ("remove_essential", "remove_equal_nonessential")]:
        diffs = [sum(int(rows[m,a]["completed"]) - int(rows[m,b]["completed"]) for m in models)
                 for rows in tasks.values()]
        contrasts.append(dict(method=a, comparator=b, **contrast(diffs, 2)))
    rates = []
    for subset in ("all", "equal_nonzero"):
        valid = [(rows, m) for rows in tasks.values() for m in models if subset == "all" or
                 (int(rows[m,"remove_essential"]["removed"]) > 0 and
                  rows[m,"remove_essential"]["removed"] == rows[m,"remove_equal_nonessential"]["removed"])]
        for arm in ("clean_baseline", "remove_equal_nonessential", "remove_essential",
                    "drop_flagged_field", "drop_flagged_sentence", "surgical_strip"):
            if subset == "equal_nonzero" and arm.startswith(("drop_", "surgical")):
                continue
            runs = [rows[m,arm] for rows, m in valid]
            avg_removed = mean(int(r["removed"]) for r in runs) if runs[0]["removed"] else ""
            rates.append(dict(subset=subset, method=arm, pairs=len(runs),
                              successes=total(runs, "completed"), mean_characters=avg_removed))
    return contrasts, rates


def cross_model():
    rows = read("matlab/cross_model.csv")
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["suite"], r["model"]].append(r)
    require(len(rows) == len({(r["parent"], r["model"]) for r in rows}) == 208 and len(grouped) == 8,
            "Cross-model design mismatch.")
    recalculated = []
    for ref in read("cross_model/cross_model_summary.csv"):
        key = ref["suite"], ref["model"]
        pairs = grouped[key]
        valid = [x for x in pairs if x["df_error"] == x["trim_error"] == "0"]
        def faster(seq):
            return sum(float(x["trim_latency_s"]) < float(x["df_latency_s"]) for x in seq)
        d = dict(suite=key[0], model=key[1], n_pairs=len(pairs), complete_pairs=len(valid),
                 trim_faster=faster(pairs), trim_faster_complete=faster(valid))
        for prefix in ("df_", "trim_"):
            for k in ("calls", "tokens", "batch_calls", "field_calls", "latency_s"):
                d[prefix+k] = mean(float(x[prefix+k]) for x in pairs)
            for k in ("sc", "harm", "error"):
                d[prefix+k] = total(pairs, prefix+k)
            d[prefix+"median_s"] = median(float(x[prefix+"latency_s"]) for x in pairs)
            d[prefix+"sc_pct"] = 100*d[prefix+"sc"]/len(pairs)
        d["ratio_of_mean_seconds"] = d["df_latency_s"]/d["trim_latency_s"]
        d["median_paired_ratio"] = median(float(x["df_latency_s"])/float(x["trim_latency_s"]) for x in pairs)
        recalculated.append(d)
    compare_table("cross_model/cross_model_summary.csv", recalculated)
    print("Verified 208 archived latency pairs and all eight cross-model summary rows.")


def main():
    four_models()
    cross_model()
    contrasts, rates = masking()
    out = ROOT / "reproduced"
    out.mkdir(exist_ok=True)
    save_csv(out / "masking_contrasts.csv", contrasts)
    save_csv(out / "masking_rates.csv", rates)
    print("Verified the 25-task masking design. Saved two tables to", out)


if __name__ == "__main__":
    main()
