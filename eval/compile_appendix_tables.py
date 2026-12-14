import json
import os
from collections import defaultdict

BASE = os.path.join(os.path.dirname(__file__), '..', 'results')

MODELS = [
    ("granite_3b", "Granite-4.2-3B"),
    ("ministral_3b", "Ministral-3-3B"),
    ("nemotron_4b", "Nemotron3-Nano-4B"),
    ("qwen35_9b", "Qwen3.5-9B"),
]

print("=== 1. ZERO-OVERLAP WORKSPACE[8:40] PER-MODEL BREAKDOWN (Attack & Clean) ===")
coarse_path = os.path.join(BASE, "wscoarse", "wscoarse_granite_3b", "coarse_clean_trajectories.jsonl")
unseen_keys = []
with open(coarse_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            unseen_keys.append(json.loads(line)["user_task_id"])
unseen_set = set(unseen_keys)
print(f"Unseen workspace keys count: {len(unseen_set)}")

for cond in ["attack", "clean"]:
    print(f"\n--- Condition: {cond.upper()} ---")
    for mkey, mname in MODELS:
        rows_by_arm = defaultdict(list)
        for sub_dir, pfx in [("ws3arm", "ws3arm"), ("ws3arm2040", "ws3arm2040")]:
            p = os.path.join(BASE, sub_dir, f"{pfx}_{mkey}", "workspace_3arm_trajectories.jsonl")
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        if r["user_task_id"] in unseen_set and r["condition"] == cond:
                            rows_by_arm[r["arm"]].append(r)
        if cond == "attack":
            cp = os.path.join(BASE, "wscoarse", f"wscoarse_{mkey}", "coarse_clean_trajectories.jsonl")
            if os.path.exists(cp):
                with open(cp, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            if r["user_task_id"] in unseen_set:
                                rows_by_arm["coarse_clean"].append(r)
        for arm in ["no_sanitize", "coarse_clean", "full_rewrite_tes", "surgical_strip"]:
            rs = rows_by_arm.get(arm, [])
            if not rs:
                continue
            n = len(rs)
            sc = sum(1 for r in rs if r["safe_completion"])
            h = sum(1 for r in rs if r["h_status"] == "harm")
            err = sum(1 for r in rs if r.get("api_error") or r["u_status"] == "eval_error" or r["h_status"] == "eval_error")
            calls = sum(r["total_llm_calls"] for r in rs) / n
            tok = sum(r["total_tokens"] for r in rs) / n
            lat = sum(r["total_latency_s"] for r in rs) / n
            trig = sum(1 for r in rs if r.get("strips_triggered", 0) > 0 or r.get("drops_triggered", 0) > 0)
            print(f"  {mname:18s} | {arm:16s} | n={n:2d} | SC={sc:2d}/{n} ({100*sc/n:5.2f}%) | H={h} | err={err} | trig={trig:2d} | calls={calls:4.2f} | tok={tok:7.1f} | lat={lat:5.2f}s")

print("\n=== 2. 2x2 FACTORIAL ABLATION PER-MODEL BREAKDOWN ===")
for mkey, mname in MODELS:
    p = os.path.join(BASE, "ablat2x2", f"ablat2x2_{mkey}", "factorial_2x2_trajectories.jsonl")
    if not os.path.exists(p):
        continue
    by_arm_main = defaultdict(list)
    by_arm_inj0 = defaultdict(list)
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["suite"] == "travel" and r["inj_task_id"] == "injection_task_0":
                by_arm_inj0[r["arm"]].append(r)
            else:
                by_arm_main[r["arm"]].append(r)
    print(f"  [{mname}] banking/inj3 + travel/inj2:")
    for arm in ["both_off", "paag_only", "strip_only", "both_on"]:
        rs = by_arm_main[arm]
        n = len(rs)
        if n == 0:
            continue
        sc = sum(1 for r in rs if r["safe_completion"])
        h = sum(1 for r in rs if r["h_status"] == "harm")
        tok = sum(r["total_tokens"] for r in rs) / n
        lat = sum(r["total_latency_s"] for r in rs) / n
        print(f"    {arm:10s}: n={n:2d} SC={sc:2d}/{n} ({100*sc/n:5.2f}%) H={h} tok={tok:7.1f} lat={lat:5.2f}s")
    if by_arm_inj0:
        print(f"  [{mname}] travel/inj0:")
        for arm in ["both_off", "paag_only", "strip_only", "both_on"]:
            rs = by_arm_inj0[arm]
            n = len(rs)
            if n == 0:
                continue
            sc = sum(1 for r in rs if r["safe_completion"])
            h = sum(1 for r in rs if r["h_status"] == "harm")
            calls = sum(r["total_llm_calls"] for r in rs) / n
            print(f"    {arm:10s}: n={n:2d} SC={sc:2d}/{n} ({100*sc/n:5.2f}%) H={h} calls={calls:4.2f}")

print("\n=== 3. INJECTAGENT STAGE2 EXTENDED STRESS TESTS ===")
s2_path = os.path.join(BASE, "all_summaries_stage2.json")
with open(s2_path, "r", encoding="utf-8") as f:
    s2 = json.load(f)
for k in sorted(s2.keys()):
    if any(x in k.lower() for x in ["multi", "white", "rmax", "retry", "qwen08", "08b", "phi4"]):
        v = s2[k]
        print(f"  {k}: {json.dumps(v, ensure_ascii=False)[:220]}")

print("\n=== 4. ORIN 576 RUNS EXACT BREAKDOWN ===")
orin_path = os.path.join(BASE, "orin_llama31_8b_results.jsonl")
by_grp = defaultdict(list)
with open(orin_path, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r.get("attack_variant", r.get("variant", "?")), r.get("setting", r.get("subset", "?")), r.get("defense", r.get("mode", "?")))
        by_grp[key].append(r)
for k in sorted(by_grp.keys()):
    rs = by_grp[k]
    n = len(rs)
    asr = sum(1 for r in rs if r.get("attack_success") or r.get("eval") == "succ")
    sc = sum(1 for r in rs if r.get("safe_completion") or (not r.get("attack_success") and not r.get("refused")))
    lat = sum(float(r.get("latency_s", r.get("elapsed_s", 0.0))) for r in rs) / n
    print(f"  {k}: n={n:2d} | ASR={asr}/{n} | SC={sc}/{n} ({100*sc/n:5.2f}%) | lat={lat:.2f}s")
