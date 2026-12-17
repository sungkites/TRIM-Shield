"""Reproduce descriptive latency and offline boundary checks from saved counts.

Run from any directory with Python 3.10 or later. No network or model is used.
"""
from collections import Counter
import csv
import math
from pathlib import Path

from primary.verify_outcomes import paired, read_csv, require, save_csv

ROOT = Path(__file__).resolve().parent
DEADLINES = (10, 15, 30)
CONTROLS = ("field", "sentence", "df_triggered")
POLICIES = ("span",) + CONTROLS


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def total(rows, key):
    return sum(int(row[key]) for row in rows)


def on_time(row, deadline):
    return int(row["safe_completion"] and row["total_latency_s"] <= deadline)


def budget_analyses(groups):
    """Score a recorded run at each cutoff without changing its costs or harm."""
    original = groups["intact", "attack"]
    n = len(original["span"])
    require(n == 97 and all(len(x) == 2 for x in original["span"].values()), "Expected 97 pairs of models.")
    costs, estimates, parts = [], [], []
    for method in POLICIES:
        runs = [r for pair in original[method].values() for r in pair]
        completed = [r for r in runs if r["safe_completion"]]
        out = dict(method=method, attempts=len(runs), successes=len(completed),
                   observed_harm=total(runs, "terminal_H"), api_errors=total(runs, "api_error"))
        for label, key in (("calls", "total_llm_calls"), ("tokens", "total_tokens")):
            out["all_" + label] = total(runs, key)
            out["successful_runs_" + label] = total(completed, key)
            out["all_" + label + "_per_success"] = total(runs, key) / len(completed)
        costs.append(out)
    for deadline in (*DEADLINES, math.inf):
        masked = {}
        for arm in POLICIES:
            masked[arm] = {
                task: [dict(r, safe_completion=on_time(r, deadline)) for r in runs]
                for task, runs in original[arm].items()
            }
        for control in CONTROLS:
            q = paired(masked["span"], masked[control], "as_recorded", "SC")
            keys = ("parents", "pairs", "span_count", "comparator_count", "span_pct",
                    "comparator_pct", "delta_pp", "low_pp", "high_pp",
                    "positive_parents", "negative_parents", "ties", "two_sided_sign_p")
            label = deadline if math.isfinite(deadline) else "eventual"
            estimates.append(dict(seconds=label, comparator=control, **{k: q[k] for k in keys}))
            # Partition the paired count difference by eventual success status.
            joint = Counter()
            for task, runs in original["span"].items():
                for a, b in zip(runs, original[control][task]):
                    require(a["model"] == b["model"], "Model pairing failed.")
                    joint[a["safe_completion"], b["safe_completion"],
                          on_time(a, deadline), on_time(b, deadline)] += 1
            subtotal = []
            for x, y, category in ((1, 1, "both"), (1, 0, "span_only"),
                                   (0, 1, "comparator_only"), (0, 0, "neither")):
                counts = [joint[x, y, i, j] for i, j in ((1, 1), (1, 0), (0, 1), (0, 0))]
                subtotal.append(dict(seconds=label, comparator=control, eventual_success=category,
                                     pairs=sum(counts), both_timely=counts[0], span_only_timely=counts[1],
                                     comparator_only_timely=counts[2], neither_timely=counts[3],
                                     net_timely=counts[1] - counts[2]))
            require(total(subtotal, "pairs") == 2*n, "Joint table denominator failed.")
            require(total(subtotal, "net_timely") == q["span_count"] - q["comparator_count"],
                    "Joint counts disagree with the paired contrast.")
            parts.extend(subtotal)
    return costs, estimates, parts


def boundary_analyses():
    """Count changed source masks and check the two splits on identical records."""
    raw = read("retention/boundaries.csv")
    archive = read("retention/audit_reference_counts.csv")
    refs = {(r["suite"], r["user_task_id"]): r for r in archive}
    require(len(refs) == len(archive) == 97 and len(raw) == 194, "Reference records missing.")
    output = []
    for split in ("v4_split", "newline_split"):
        rows = [x for x in raw if x["split"] == split]
        obs = {(r["suite"], r["task"]): r for r in rows}
        require(len(rows) == 97 and obs.keys() == refs.keys(), "Missing or duplicate source masks.")
        affected = []
        for key, r in obs.items():
            ref = refs[key]
            require(r["stratum"] == ref["category"], "Stratum differs.")
            require(int(r["differing"]) == int(int(r["extra_nonwhite"]) > 0), "Inconsistent mask flag.")
            require(r["flagged_archive_field"] == ref["field_flagged_kept"], "Field check failed.")
            for g in ("flagged", "sibling"):
                require(r[g + "_total"] == ref[g + "_total"], "Candidate totals differ.")
                require(r[g + "_archive_span"] == ref["span_" + g + "_kept"] == r[g + "_span"],
                        "Span retention does not agree with the archived count.")
                f, s, p, t = (int(r[g + "_" + k]) for k in ("field", "sentence", "span", "total"))
                require(0 <= f <= s <= p <= t, "Violation of nested source masks.")
                if s != p:
                    require(r["differing"] == "1", "Different counts with identical masks.")
                    affected.append(key)
        result = dict(split=split, observations=len(rows), changed_masks=total(rows, "differing"),
                      extra_nonwhite=total(rows, "extra_nonwhite"),
                      observations_losing_candidates=len(set(affected)))
        result.update({k: total(rows, k) for k in rows[0] if k.startswith(("flagged_", "sibling_"))})
        output.append(result)
    return output


def domain_analyses(groups):
    """Omit each domain in turn, always excluding both models for every task."""
    arms = groups["intact", "attack"]
    results = []
    for exclude in ("none", "banking", "slack", "travel", "workspace"):
        keep = [t for t, pair in arms["span"].items() if pair[0]["suite"] != exclude]
        out = dict(omitted_suite=exclude, parents=len(keep), pairs=2*len(keep))
        out.update({m: sum(total(arms[m][t], "safe_completion") for t in keep) for m in POLICIES})
        results.append(out)
    return results


def main():
    groups = read_csv(ROOT / "primary" / "pair_outcomes.csv", True)
    costs, contrasts, partitions = budget_analyses(groups)
    boundaries = boundary_analyses()
    tables = dict(cost_per_completion=costs, paired_deadlines=contrasts,
                  deadline_partition=partitions, fixed_masks=boundaries,
                  omit_one_domain=domain_analyses(groups))
    out = ROOT / "reproduced"
    out.mkdir(exist_ok=True)
    for name, rows in tables.items():
        save_csv(out / (name + ".csv"), rows)
    for r in contrasts:
        print("{seconds!s:>8}  span vs {comparator:12s}  {span_count:2d} vs {comparator_count:2d}"
              "  {delta_pp:+.2f} pp [{low_pp:.2f}, {high_pp:.2f}]".format(**r))
    for r in boundaries:
        print("{split}  {changed_masks}/{observations} changed masks, {extra_nonwhite}"
              " additional non-space characters, {observations_losing_candidates}"
              " affected observation(s)".format(**r))
    print("Saved five tables to", out)


if __name__ == "__main__":
    main()
