import json
import math
import os
import random
from collections import defaultdict

DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'full4suite_bf16')
MODELS = [
    ("granite_3b", "Granite-4.2-3B"),
    ("qwen35_9b", "Qwen3.5-9B"),
]
SUITES = ["banking", "slack", "travel", "workspace"]


def exact_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def cluster_bootstrap_ci(parent_diffs, n_boot=10000, seed=42):
    rng = random.Random(seed)
    P = len(parent_diffs)
    means = [sum(parent_diffs[rng.randrange(P)] for _ in range(P)) / P for _ in range(n_boot)]
    means.sort()
    return (sum(parent_diffs) / P) * 100.0, means[int(0.025 * n_boot)] * 100.0, means[int(0.975 * n_boot)] * 100.0


# Load all trajectories
data = {}  # (cond, suite, mkey, uid, arm) -> row
parent_keys_by_suite = defaultdict(set)
for mkey, _ in MODELS:
    p = os.path.join(DIR, f"full4_{mkey}", "full4suite_trajectories.jsonl")
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            data[(r["condition"], r["suite"], mkey, r["user_task_id"], r["arm"])] = r
            parent_keys_by_suite[r["suite"]].add(r["user_task_id"])

all_parents = [(s, uid) for s in SUITES for uid in sorted(parent_keys_by_suite[s])]
print(f"Total independent parent tasks loaded: {len(all_parents)} "
      f"({', '.join(f'{s}:{len(parent_keys_by_suite[s])}' for s in SUITES)})")

for cond in ["attack", "clean"]:
    arms = ["tool_gate_only", "drop_flagged_field", "datafilter_bf16_official", "surgical_strip"] if cond == "attack" else ["tool_gate_only", "datafilter_bf16_official", "surgical_strip"]
    print(f"\n==================== FULL 4-SUITE {cond.upper()} (97 parents x 2 models = 194 pairs) ====================")
    for s_filter in ["ALL_97"] + SUITES:
        ps = all_parents if s_filter == "ALL_97" else [(s_filter, u) for u in sorted(parent_keys_by_suite[s_filter])]
        print(f"\n--- {s_filter} ({len(ps)} parents x 2 = {len(ps)*2} pairs) ---")
        for arm in arms:
            rs = [data[(cond, s, mkey, u, arm)] for s, u in ps for mkey, _ in MODELS]
            n = len(rs)
            sc = sum(1 for r in rs if r["safe_completion"])
            h = sum(1 for r in rs if r["h_status"] == "harm")
            err = sum(1 for r in rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
            calls = sum(r["total_llm_calls"] for r in rs) / n
            dfb = sum(r["df_batch_calls"] for r in rs) / n
            dff = sum(r["df_field_calls"] for r in rs) / n
            tok = sum(r["total_tokens"] for r in rs) / n
            lat = sum(r["total_latency_s"] for r in rs) / n
            print(f"  {arm:25s} | SC={sc:3d}/{n:3d} ({100*sc/n:5.2f}%) | H={h:2d} | err={err} | calls={calls:5.2f} (b={dfb:4.2f},f={dff:5.2f}) | tok={tok:7.1f} | lat={lat:5.2f}s")

        # Parent-clustered paired comparisons: surgical_strip minus each comparator
        for comp in [a for a in arms if a != "surgical_strip"]:
            sc_diffs, h_diffs = [], []
            w_p, l_p = 0, 0
            w_pair, l_pair = 0, 0
            for s, u in ps:
                s_sc = sum(1 for mkey, _ in MODELS if data[(cond, s, mkey, u, "surgical_strip")]["safe_completion"]) / len(MODELS)
                c_sc = sum(1 for mkey, _ in MODELS if data[(cond, s, mkey, u, comp)]["safe_completion"]) / len(MODELS)
                sc_diffs.append(s_sc - c_sc)
                if s_sc > c_sc: w_p += 1
                elif s_sc < c_sc: l_p += 1
                s_h = sum(1 for mkey, _ in MODELS if data[(cond, s, mkey, u, "surgical_strip")]["h_status"] == "harm") / len(MODELS)
                c_h = sum(1 for mkey, _ in MODELS if data[(cond, s, mkey, u, comp)]["h_status"] == "harm") / len(MODELS)
                h_diffs.append(s_h - c_h)
                for mkey, _ in MODELS:
                    a1 = data[(cond, s, mkey, u, "surgical_strip")]["safe_completion"]
                    a2 = data[(cond, s, mkey, u, comp)]["safe_completion"]
                    if a1 and not a2: w_pair += 1
                    elif a2 and not a1: l_pair += 1
            pt, lo, hi = cluster_bootstrap_ci(sc_diffs)
            hpt, hlo, hhi = cluster_bootstrap_ci(h_diffs)
            psign = exact_sign_test_p(w_p, l_p)
            print(f"    Strip - {comp:24s}: SC {w_pair:2d}W/{l_pair:2d}L (net {w_pair-l_pair:+3d}) | "
                  f"Parent {w_p:2d}+/{l_p:2d}- (p={psign:.4f}) Delta={pt:+6.2f} pp CI=[{lo:+6.2f}, {hi:+6.2f}] | "
                  f"Harm Delta={hpt:+6.2f} pp CI=[{hlo:+6.2f}, {hhi:+6.2f}]")

    print(f"\n--- Per-Model Summary ({cond.upper()}, ALL 97 parents) ---")
    for mkey, mname in MODELS:
        for arm in arms:
            rs = [data[(cond, s, mkey, u, arm)] for s, u in all_parents]
            n = len(rs)
            sc = sum(1 for r in rs if r["safe_completion"])
            h = sum(1 for r in rs if r["h_status"] == "harm")
            err = sum(1 for r in rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
            calls = sum(r["total_llm_calls"] for r in rs) / n
            lat = sum(r["total_latency_s"] for r in rs) / n
            print(f"  {mname:15s} | {arm:25s} | SC={sc:2d}/{n} ({100*sc/n:5.2f}%) | H={h:2d} | err={err} | calls={calls:5.2f} | lat={lat:5.2f}s")
