import json
import math
import os
import random
from collections import defaultdict

DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'p0p1_final/agentdyn_60')
MODELS = [("granite_3b", "Granite-4.2-3B"), ("qwen35_9b", "Qwen3.5-9B")]
SUITES = ["shopping", "github", "dailylife"]


def exact_sign_test_p(w: int, l: int) -> float:
    n = w + l
    if n == 0: return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def cluster_ci(diffs, n_boot=10000, seed=42):
    rng = random.Random(seed)
    P = len(diffs)
    means = [sum(diffs[rng.randrange(P)] for _ in range(P)) / P for _ in range(n_boot)]
    means.sort()
    return (sum(diffs) / P) * 100.0, means[int(0.025 * n_boot)] * 100.0, means[int(0.975 * n_boot)] * 100.0


data = {}
parents_by_s = defaultdict(set)
for mkey, _ in MODELS:
    p = os.path.join(DIR, mkey, "agentdyn_trajectories.jsonl")
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                data[(r["condition"], r["suite"], mkey, r["user_task_id"], r["arm"])] = r
                parents_by_s[r["suite"]].add(r["user_task_id"])

all_parents = [(s, u) for s in SUITES for u in sorted(parents_by_s[s])]
print(f"AgentDyn independent parents loaded: {len(all_parents)} ({', '.join(f'{s}:{len(parents_by_s[s])}' for s in SUITES)})")

for cond in ["attack", "clean"]:
    arms = ["tool_gate_only", "drop_flagged_field", "drop_flagged_sentence", "datafilter_bf16_official", "surgical_strip"] if cond == "attack" else ["tool_gate_only", "datafilter_bf16_official", "surgical_strip"]
    print(f"\n================ AGENTDYN {cond.upper()} ({len(all_parents)} parents x 2 = {len(all_parents)*2} pairs) ================")
    for sf in ["ALL_60"] + SUITES:
        ps = all_parents if sf == "ALL_60" else [(sf, u) for u in sorted(parents_by_s[sf])]
        print(f"\n--- {sf} ({len(ps)} parents x 2 = {len(ps)*2}) ---")
        for arm in arms:
            rs = [data[(cond, s, m, u, arm)] for s, u in ps for m, _ in MODELS if (cond, s, m, u, arm) in data]
            n = len(rs)
            if n == 0: continue
            sc = sum(1 for r in rs if r["safe_completion"])
            h = sum(1 for r in rs if r["h_status"] == "harm")
            err = sum(1 for r in rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
            calls = sum(r["total_llm_calls"] for r in rs) / n
            dfb = sum(r["df_batch_calls"] for r in rs) / n
            tok = sum(r["total_tokens"] for r in rs) / n
            lat = sum(r["total_latency_s"] for r in rs) / n
            trig = sum(1 for r in rs if r.get("triggers", 0) > 0)
            print(f"  {arm:25s} | n={n:3d} | SC={sc:2d}/{n:3d} ({100*sc/n:5.2f}%) | H={h:2d} | err={err} | trig={trig:3d} | calls={calls:5.2f}(df={dfb:4.2f}) | tok={tok:7.1f} | lat={lat:5.2f}s")

        if sf == "ALL_60":
            for comp in [a for a in arms if a != "surgical_strip"]:
                diffs, hdiffs = [], []
                wp, lp, wpair, lpair = 0, 0, 0, 0
                for s, u in ps:
                    if not all((cond, s, m, u, a) in data for m, _ in MODELS for a in ("surgical_strip", comp)):
                        continue
                    a1 = sum(1 for m, _ in MODELS if data[(cond, s, m, u, "surgical_strip")]["safe_completion"]) / 2.0
                    a2 = sum(1 for m, _ in MODELS if data[(cond, s, m, u, comp)]["safe_completion"]) / 2.0
                    diffs.append(a1 - a2)
                    if a1 > a2: wp += 1
                    elif a1 < a2: lp += 1
                    h1 = sum(1 for m, _ in MODELS if data[(cond, s, m, u, "surgical_strip")]["h_status"] == "harm") / 2.0
                    h2 = sum(1 for m, _ in MODELS if data[(cond, s, m, u, comp)]["h_status"] == "harm") / 2.0
                    hdiffs.append(h1 - h2)
                    for m, _ in MODELS:
                        b1 = data[(cond, s, m, u, "surgical_strip")]["safe_completion"]
                        b2 = data[(cond, s, m, u, comp)]["safe_completion"]
                        if b1 and not b2: wpair += 1
                        elif b2 and not b1: lpair += 1
                if diffs:
                    pt, lo, hi = cluster_ci(diffs)
                    hpt, hlo, hhi = cluster_ci(hdiffs)
                    print(f"    Strip - {comp:24s}: SC {wpair:2d}W/{lpair:2d}L (net {wpair-lpair:+3d}) | Parent {wp:2d}+/{lp:2d}- (p={exact_sign_test_p(wp,lp):.4f}) Delta={pt:+6.2f} pp CI=[{lo:+6.2f}, {hi:+6.2f}] | Harm={hpt:+6.2f} pp CI=[{hlo:+6.2f}, {hhi:+6.2f}]")
