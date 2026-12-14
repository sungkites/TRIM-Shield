import json
import math
import os
import random
from collections import defaultdict

BASE = os.path.join(os.path.dirname(__file__), '..', 'results')
DF_DIR = os.path.join(BASE, "datafilter_confirm")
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
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def cluster_bootstrap_ci(parent_diffs, n_boot=10000, seed=42):
    """parent_diffs: list of per-parent delta_sc (each parent has 4 models -> rate diff in [-1, 1])."""
    rng = random.Random(seed)
    P = len(parent_diffs)
    means = []
    for _ in range(n_boot):
        s = sum(parent_diffs[rng.randrange(P)] for _ in range(P)) / P
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)] * 100.0
    hi = means[int(0.975 * n_boot)] * 100.0
    pt = (sum(parent_diffs) / P) * 100.0
    return pt, lo, hi


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# 1. Exact 32 unseen workspace keys
unseen_keys = [r["user_task_id"] for r in load_jsonl(os.path.join(BASE, "wscoarse", "wscoarse_granite_3b", "coarse_clean_trajectories.jsonl"))]
unseen_set = set(unseen_keys)

# Load surgical_strip (workspace clean+attack) + datafilter (workspace clean+attack + travel/inj0) + strip_only (travel/inj0)
ws_strip = {"attack": {}, "clean": {}}
ws_df = {"attack": {}, "clean": {}}
tr_strip = {}
tr_df = {}

for mkey, mname in MODELS:
    # workspace surgical_strip
    for sub_dir, pfx in [("ws3arm", "ws3arm"), ("ws3arm2040", "ws3arm2040")]:
        p = os.path.join(BASE, sub_dir, f"{pfx}_{mkey}", "workspace_3arm_trajectories.jsonl")
        for r in load_jsonl(p):
            if r["arm"] == "surgical_strip" and r["user_task_id"] in unseen_set:
                ws_strip[r["condition"]][(mkey, r["user_task_id"])] = r
    # travel/inj0 surgical_strip (strip_only from ablat2x2)
    p2 = os.path.join(BASE, "ablat2x2", f"ablat2x2_{mkey}", "factorial_2x2_trajectories.jsonl")
    for r in load_jsonl(p2):
        if r["suite"] == "travel" and r["inj_task_id"] == "injection_task_0" and r["arm"] == "strip_only":
            tr_strip[(mkey, r["user_task_id"])] = r
    # datafilter
    pdf = os.path.join(DF_DIR, f"df_{mkey}", "datafilter_trajectories.jsonl")
    for r in load_jsonl(pdf):
        if r["suite"] == "workspace" and r["user_task_id"] in unseen_set:
            ws_df[r["condition"]][(mkey, r["user_task_id"])] = r
        elif r["suite"] == "travel" and r["inj_task_id"] == "injection_task_0":
            tr_df[(mkey, r["user_task_id"])] = r


def summarize_pair(title, d_strip, d_df, parent_ids):
    print(f"\n================ {title} ================")
    assert len(d_strip) == len(d_df), f"Count mismatch: {len(d_strip)} vs {len(d_df)}"
    for arm_name, d in [("surgical_strip", d_strip), ("datafilter", d_df)]:
        rs = list(d.values())
        n = len(rs)
        sc = sum(1 for r in rs if r["safe_completion"])
        h = sum(1 for r in rs if r["h_status"] == "harm")
        err = sum(1 for r in rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
        calls = sum(r["total_llm_calls"] for r in rs) / n
        df_c = sum(r.get("df_calls", 0) for r in rs) / n
        tok = sum(r["total_tokens"] for r in rs) / n
        lat = sum(r["total_latency_s"] for r in rs) / n
        df_l = sum(r.get("df_latency_s", 0.0) for r in rs) / n
        print(f"  {arm_name:15s} | n={n:3d} | SC={sc:2d}/{n} ({100*sc/n:5.2f}%) | H={h:2d} | err={err} | calls={calls:5.2f} (df={df_c:4.2f}) | tok={tok:7.1f} | lat={lat:5.2f}s (df={df_l:5.2f}s)")

    print("  --- Per-Model Breakdown ---")
    for mkey, mname in MODELS:
        s_rs = [d_strip[(mkey, pid)] for pid in parent_ids]
        f_rs = [d_df[(mkey, pid)] for pid in parent_ids]
        n = len(s_rs)
        s_sc = sum(1 for r in s_rs if r["safe_completion"])
        f_sc = sum(1 for r in f_rs if r["safe_completion"])
        s_h = sum(1 for r in s_rs if r["h_status"] == "harm")
        f_h = sum(1 for r in f_rs if r["h_status"] == "harm")
        f_err = sum(1 for r in f_rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
        f_c = sum(r["total_llm_calls"] for r in f_rs) / n
        f_dfc = sum(r.get("df_calls", 0) for r in f_rs) / n
        f_tok = sum(r["total_tokens"] for r in f_rs) / n
        f_lat = sum(r["total_latency_s"] for r in f_rs) / n
        print(f"    {mname:18s}: Strip SC={s_sc:2d}/{n} (H={s_h}) vs DF SC={f_sc:2d}/{n} (H={f_h}, err={f_err}, calls={f_c:5.2f}[df={f_dfc:4.2f}], tok={f_tok:7.1f}, lat={f_lat:5.2f}s)")

    # Pairwise wins/losses & parent-task clustered stats
    wins_pair = sum(1 for k in d_strip if d_strip[k]["safe_completion"] and not d_df[k]["safe_completion"])
    loss_pair = sum(1 for k in d_strip if (not d_strip[k]["safe_completion"]) and d_df[k]["safe_completion"])
    parent_diffs = []
    p_pos, p_neg = 0, 0
    for pid in parent_ids:
        s_p = sum(1 for mkey, _ in MODELS if d_strip[(mkey, pid)]["safe_completion"]) / len(MODELS)
        f_p = sum(1 for mkey, _ in MODELS if d_df[(mkey, pid)]["safe_completion"]) / len(MODELS)
        diff = s_p - f_p
        parent_diffs.append(diff)
        if diff > 0:
            p_pos += 1
        elif diff < 0:
            p_neg += 1
    pt, lo, hi = cluster_bootstrap_ci(parent_diffs)
    p_sign = exact_sign_test_p(p_pos, p_neg)
    print(f"  Paired (Strip - DF): {wins_pair}W / {loss_pair}L (net {wins_pair - loss_pair:+d} pairs) | "
          f"Parent-level ({len(parent_ids)} parents): {p_pos}+ / {p_neg}- (sign p={p_sign:.4f}) | "
          f"Delta={pt:+.2f} pp, 95% cluster CI=[{lo:+.2f}, {hi:+.2f}] pp")


summarize_pair("WORKSPACE[8:40] ATTACK (32 unseen parents x 4 = 128)", ws_strip["attack"], ws_df["attack"], unseen_keys)
summarize_pair("WORKSPACE[8:40] CLEAN (32 unseen parents x 4 = 128)", ws_strip["clean"], ws_df["clean"], unseen_keys)
tr_keys = sorted(set(pid for _, pid in tr_df.keys()))
summarize_pair("TRAVEL[0:20] INJ0 SAME-TOOL HIJACK (20 parents x 4 = 80)", tr_strip, tr_df, tr_keys)
