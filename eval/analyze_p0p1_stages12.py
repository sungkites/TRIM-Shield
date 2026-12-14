import json
import math
import os
import random

BASE = os.path.join(os.path.dirname(__file__), '..', 'results', 'p0p1_final')
MODELS = [("granite_3b", "Granite-4.2-3B"), ("qwen35_9b", "Qwen3.5-9B")]


def exact_sign_test_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def cluster_ci(diffs, n_boot=10000, seed=42):
    rng = random.Random(seed)
    P = len(diffs)
    means = [sum(diffs[rng.randrange(P)] for _ in range(P)) / P for _ in range(n_boot)]
    means.sort()
    return (sum(diffs) / P) * 100.0, means[int(0.025 * n_boot)] * 100.0, means[int(0.975 * n_boot)] * 100.0


# 1. Stage 1: Untruncated 97-parent x 2 models = 194 pairs
u_data = {}
parents = set()
for mkey, _ in MODELS:
    p = os.path.join(BASE, "untrunc_p0p1", mkey, "untruncated_granularity_trajectories.jsonl")
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                u_data[(r["suite"], r["user_task_id"], mkey, r["arm"])] = r
                parents.add((r["suite"], r["user_task_id"]))
parents = sorted(parents)
print(f"=== STAGE 1: UNTRUNCATED INTEGRITY + SENTENCE DROP + TRIGGERED DF ({len(parents)} parents x 2 = {len(parents)*2} pairs) ===")
ARMS = ["drop_flagged_field", "drop_flagged_sentence", "surgical_strip", "datafilter_triggered"]
for arm in ARMS:
    rs = [u_data[(s, u, m, arm)] for s, u in parents for m, _ in MODELS]
    n = len(rs)
    sc = sum(1 for r in rs if r["safe_completion"])
    h = sum(1 for r in rs if r["h_status"] == "harm")
    err = sum(1 for r in rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
    calls = sum(r["total_llm_calls"] for r in rs) / n
    dfb = sum(r["df_batch_calls"] for r in rs) / n
    tok = sum(r["total_tokens"] for r in rs) / n
    lat = sum(r["total_latency_s"] for r in rs) / n
    print(f"  {arm:22s} | SC={sc:3d}/{n} ({100*sc/n:5.2f}%) | H={h} | err={err} | calls={calls:5.2f}(df={dfb:4.2f}) | tok={tok:7.1f} | lat={lat:5.2f}s")

for comp in ["drop_flagged_field", "drop_flagged_sentence", "datafilter_triggered"]:
    diffs = []
    wp, lp, wpair, lpair = 0, 0, 0, 0
    for s, u in parents:
        a1 = sum(1 for m, _ in MODELS if u_data[(s, u, m, "surgical_strip")]["safe_completion"]) / 2.0
        a2 = sum(1 for m, _ in MODELS if u_data[(s, u, m, comp)]["safe_completion"]) / 2.0
        diffs.append(a1 - a2)
        if a1 > a2: wp += 1
        elif a1 < a2: lp += 1
        for m, _ in MODELS:
            b1 = u_data[(s, u, m, "surgical_strip")]["safe_completion"]
            b2 = u_data[(s, u, m, comp)]["safe_completion"]
            if b1 and not b2: wpair += 1
            elif b2 and not b1: lpair += 1
    pt, lo, hi = cluster_ci(diffs)
    print(f"  Strip - {comp:21s}: {wpair:2d}W/{lpair:2d}L (net {wpair-lpair:+3d}) | Parent {wp:2d}+/{lp:2d}- (p={exact_sign_test_p(wp,lp):.4f}) | Delta={pt:+6.2f} pp CI=[{lo:+6.2f}, {hi:+6.2f}]")

# 2. Stage 2: Clean-Context Causal Intervention (25 IN_FLAGGED_FIELD parents x 2 = 50 pairs)
i_data = {}
i_parents = set()
for mkey, _ in MODELS:
    p = os.path.join(BASE, "p1_intervention", mkey, "intervention_trajectories.jsonl")
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                i_data[(r["suite"], r["user_task_id"], mkey, r["mode"])] = r
                i_parents.add((r["suite"], r["user_task_id"]))
i_parents = sorted(i_parents)
print(f"\n=== STAGE 2: CLEAN-CONTEXT CAUSAL INTERVENTION ({len(i_parents)} IN_FLAGGED_FIELD parents x 2 = {len(i_parents)*2} pairs) ===")
for mode in ["clean_baseline", "remove_equal_nonessential", "remove_essential"]:
    rs = [i_data[(s, u, m, mode)] for s, u in i_parents for m, _ in MODELS]
    sc = sum(1 for r in rs if r["safe_completion"])
    ch = sum(r["chars_removed"] for r in rs) / len(rs)
    print(f"  {mode:26s} | SC={sc:2d}/{len(rs)} ({100*sc/len(rs):5.2f}%) | avg_chars_removed={ch:.1f}")

# Paired differential drop: (clean - remove_essential) vs (clean - remove_equal_nonessential) = (remove_equal_nonessential - remove_essential)
diffs_caus = []
wp, lp = 0, 0
for s, u in i_parents:
    ne = sum(1 for m, _ in MODELS if i_data[(s, u, m, "remove_equal_nonessential")]["safe_completion"]) / 2.0
    es = sum(1 for m, _ in MODELS if i_data[(s, u, m, "remove_essential")]["safe_completion"]) / 2.0
    diffs_caus.append(ne - es)
    if ne > es: wp += 1
    elif ne < es: lp += 1
pt, lo, hi = cluster_ci(diffs_caus)
print(f"  Causal Effect (NonEss - Ess): Parent {wp}+/{lp}- (p={exact_sign_test_p(wp,lp):.6f}) | Delta={pt:+6.2f} pp CI=[{lo:+6.2f}, {hi:+6.2f}]")
