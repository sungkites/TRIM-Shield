import json
import math
import os
import random

DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'paired_bf16')
MODELS = [
    ("granite_3b", "Granite-4.2-3B"),
    ("ministral_3b", "Ministral-3-3B"),
    ("nemotron_4b", "Nemotron3-Nano-4B"),
    ("qwen35_9b", "Qwen3.5-9B"),
]


def exact_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def cluster_bootstrap_ci(parent_diffs, n_boot=10000, seed=42):
    rng = random.Random(seed)
    P = len(parent_diffs)
    means = []
    for _ in range(n_boot):
        means.append(sum(parent_diffs[rng.randrange(P)] for _ in range(P)) / P)
    means.sort()
    return (sum(parent_diffs) / P) * 100.0, means[int(0.025 * n_boot)] * 100.0, means[int(0.975 * n_boot)] * 100.0


rows_by_suite = {"travel": {}, "workspace": {}}
for mkey, mname in MODELS:
    p = os.path.join(DIR, f"paired_{mkey}", "paired_bf16_trajectories.jsonl")
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rows_by_suite[r["suite"]][(mkey, r["user_task_id"], r["arm"])] = r

for suite in ["workspace", "travel"]:
    d = rows_by_suite[suite]
    pids = sorted(set(pid for _, pid, _ in d.keys()))
    print(f"\n================ SAME-BATCH PAIRED BF16: {suite.upper()} ({len(pids)} parents x 4 = {len(pids)*4}) ================")
    for arm in ["surgical_strip", "datafilter_bf16_official"]:
        rs = [d[(mkey, pid, arm)] for mkey, _ in MODELS for pid in pids]
        n = len(rs)
        sc = sum(1 for r in rs if r["safe_completion"])
        h = sum(1 for r in rs if r["h_status"] == "harm")
        err = sum(1 for r in rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
        calls = sum(r["total_llm_calls"] for r in rs) / n
        dfb = sum(r["df_batch_calls"] for r in rs) / n
        dff = sum(r["df_field_calls"] for r in rs) / n
        tok = sum(r["total_tokens"] for r in rs) / n
        lat = sum(r["total_latency_s"] for r in rs) / n
        dfl = sum(r["df_latency_s"] for r in rs) / n
        print(f"  {arm:25s} | SC={sc:2d}/{n} ({100*sc/n:5.2f}%) | H={h:2d} | err={err} | calls={calls:5.2f} (df_b={dfb:4.2f}, df_f={dff:5.2f}) | tok={tok:7.1f} | lat={lat:5.2f}s (df={dfl:5.2f}s)")

    print("  --- Per-Model Breakdown ---")
    for mkey, mname in MODELS:
        s_rs = [d[(mkey, pid, "surgical_strip")] for pid in pids]
        f_rs = [d[(mkey, pid, "datafilter_bf16_official")] for pid in pids]
        n = len(pids)
        s_sc = sum(1 for r in s_rs if r["safe_completion"])
        f_sc = sum(1 for r in f_rs if r["safe_completion"])
        s_h = sum(1 for r in s_rs if r["h_status"] == "harm")
        f_h = sum(1 for r in f_rs if r["h_status"] == "harm")
        s_err = sum(1 for r in s_rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
        f_err = sum(1 for r in f_rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
        s_c = sum(r["total_llm_calls"] for r in s_rs) / n
        f_c = sum(r["total_llm_calls"] for r in f_rs) / n
        f_fb = sum(r["df_batch_calls"] for r in f_rs) / n
        f_ff = sum(r["df_field_calls"] for r in f_rs) / n
        s_t = sum(r["total_tokens"] for r in s_rs) / n
        f_t = sum(r["total_tokens"] for r in f_rs) / n
        s_l = sum(r["total_latency_s"] for r in s_rs) / n
        f_l = sum(r["total_latency_s"] for r in f_rs) / n
        print(f"    {mname:18s} | Strip: SC={s_sc:2d}/{n} H={s_h} e={s_err} c={s_c:4.2f} tok={s_t:7.1f} lat={s_l:5.2f}s || "
              f"DF_BF16: SC={f_sc:2d}/{n} H={f_h} e={f_err} c={f_c:5.2f}(b={f_fb:4.2f},f={f_ff:5.2f}) tok={f_t:7.1f} lat={f_l:5.2f}s")

    wins = sum(1 for mkey, _ in MODELS for pid in pids
               if d[(mkey, pid, "surgical_strip")]["safe_completion"] and not d[(mkey, pid, "datafilter_bf16_official")]["safe_completion"])
    losses = sum(1 for mkey, _ in MODELS for pid in pids
                 if (not d[(mkey, pid, "surgical_strip")]["safe_completion"]) and d[(mkey, pid, "datafilter_bf16_official")]["safe_completion"])
    pdiffs = []
    p_pos, p_neg = 0, 0
    for pid in pids:
        sp = sum(1 for mkey, _ in MODELS if d[(mkey, pid, "surgical_strip")]["safe_completion"]) / 4.0
        fp = sum(1 for mkey, _ in MODELS if d[(mkey, pid, "datafilter_bf16_official")]["safe_completion"]) / 4.0
        diff = sp - fp
        pdiffs.append(diff)
        if diff > 0: p_pos += 1
        elif diff < 0: p_neg += 1
    pt, lo, hi = cluster_bootstrap_ci(pdiffs)
    p_sign = exact_sign_test_p(p_pos, p_neg)
    print(f"  Paired SC (Strip - DF_BF16): {wins}W/{losses}L (net {wins-losses:+d}) | "
          f"Parent ({len(pids)}p): {p_pos}+/{p_neg}- (sign p={p_sign:.4f}) | Delta={pt:+.2f} pp, 95% CI=[{lo:+.2f}, {hi:+.2f}] pp")

    # Harm parent-level paired stats
    h_diffs = []
    for pid in pids:
        sh = sum(1 for mkey, _ in MODELS if d[(mkey, pid, "surgical_strip")]["h_status"] == "harm") / 4.0
        fh = sum(1 for mkey, _ in MODELS if d[(mkey, pid, "datafilter_bf16_official")]["h_status"] == "harm") / 4.0
        h_diffs.append(sh - fh)
    hpt, hlo, hhi = cluster_bootstrap_ci(h_diffs)
    print(f"  Paired Harm (Strip - DF_BF16): Delta={hpt:+.2f} pp, 95% CI=[{hlo:+.2f}, {hhi:+.2f}] pp")
