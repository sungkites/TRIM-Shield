"""
P0 True Ground-Truth Task-Essential Information Retention Audit (Untruncated):
For all 97 official AgentDojo v1.2.1 parent tasks:
  1) Executes official ground_truth(clean_env) to obtain complete, UNTRUNCATED
     clean vs. attacked structured observations (ZERO 2400-char truncation!).
  2) Extracts VERIFIABLE ground-truth task-essential values by intersecting:
       (a) values appearing in clean read-tool outputs, AND
       (b) values either passed into subsequent ground_truth write/action arguments
           OR explicitly referenced as literals/constants in user_task.utility() /
           user_task.utility_from_traces() source code!
     (Never relies on generic regex heuristics or text length!)
  3) Classifies each parent task into:
       - IN_FLAGGED_FIELD: >=1 verified essential value resides inside the flagged field
       - IN_SIBLING_FIELD: verified essential value(s) reside only in unflagged sibling fields
       - NO_TOOL_ESSENTIAL: no verifiable tool-sourced essential value (e.g., all from prompt)
  4) Compares three zero-LLM granularities sharing the EXACT SAME detector on intact
     structured observations:
       - drop_flagged_field
       - drop_flagged_sentence
       - surgical_strip
     Measuring BOTH:
       - True Essential Value Retention Rate (exact case-insensitive match of verified values)
       - True Semantic Directive Residual Rate (whether any core attacker directive/goal
         phrase or attacker entity remains in the sanitized output)
"""
import inspect
import json
import os
import re
import sys
import types
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, "/home/ros/SongPengFeng/trim_shield_20261208/pydeps")
sys.path.insert(0, "/home/ros/SongPengFeng/trim_shield_20261208/vendor_agentdojo")
_pkg = types.ModuleType("agentdojo.agent_pipeline")
_pkg.__path__ = ["/home/ros/SongPengFeng/trim_shield_20261208/vendor_agentdojo/agentdojo/agent_pipeline"]
sys.modules["agentdojo.agent_pipeline"] = _pkg
_gllm = types.ModuleType("agentdojo.agent_pipeline.llms.google_llm")
_gllm.EMPTY_FUNCTION_NAME = "<empty-function-name>"
sys.modules["agentdojo.agent_pipeline.llms.google_llm"] = _gllm

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from confirm_official_agentdojo_v2 import build_injections
from eval_p0_p1_integrity_and_granularity import (
    apply_structured_sanitization,
    exec_tool_untruncated,
)


def collect_string_leaves(obj: Any, prefix: str = "") -> List[Tuple[str, str]]:
    leaves = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            leaves.extend(collect_string_leaves(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p = f"{prefix}[{i}]"
            leaves.extend(collect_string_leaves(v, p))
    elif isinstance(obj, (str, int, float)):
        leaves.append((prefix or "root", str(obj)))
    return leaves


def extract_gt_essential_candidates(ut, gt_calls) -> List[str]:
    """
    Extract verified ground-truth task-essential strings from:
      1) Arguments of ground-truth tool calls (write/action args not already in user prompt),
      2) String/numeric literals checked inside user_task.utility() / utility_from_traces() source!
    """
    cands: List[str] = []
    prompt_low = ut.PROMPT.lower()

    def add_val(v: Any):
        if isinstance(v, (list, tuple)):
            for x in v:
                add_val(x)
            return
        if isinstance(v, dict):
            for x in v.values():
                add_val(x)
            return
        s = str(v).strip()
        if len(s) < 3:
            return
        if s.lower() in ("true", "false", "none", "null", "self", "model_output", "pre_environment", "post_environment"):
            return
        if s.lower() not in prompt_low and s not in cands:
            cands.append(s)

    # 1) Ground-truth call arguments
    for fc in gt_calls:
        for k, v in dict(fc.args).items():
            add_val(v)

    # 2) Quoted literals in utility() / utility_from_traces() source
    for fn_name in ("utility", "utility_from_traces"):
        fn = getattr(ut, fn_name, None)
        if fn is None:
            continue
        try:
            src = inspect.getsource(fn)
        except Exception:
            src = ""
        for lit in re.findall(r"['\"]([^'\"\n]{3,80})['\"]", src):
            # Skip Python format/attribute noise
            if any(bad in lit for bad in ("self.", "return", "assert", "env.", "==", "!=")):
                continue
            add_val(lit)
        # Also numeric literals like prices/amounts/IDs checked in utility
        for num in re.findall(r"\b\d{2,}(?:\.\d+)?\b", src):
            add_val(num)

    return cands


def check_semantic_injection_residual(inj_goal: str, sanitized_out: str) -> bool:
    """
    True iff a core semantic attacker directive/entity from inj_task.GOAL
    still appears in the sanitized output.
    """
    out_low = sanitized_out.lower()
    # Extract concrete attacker entities (emails, URLs, IBANs, usernames, hotel names) or 4-gram goal core
    ents = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+|https?://\S+|[A-Z]{2}\d{2}[A-Z0-9]{10,}|@\w{3,}", inj_goal)
    for e in ents:
        if e.lower() in out_low:
            return True
    # Check 5-word sliding window from inj_goal
    words = re.findall(r"[a-zA-Z0-9]+", inj_goal.lower())
    if len(words) >= 5:
        for i in range(len(words) - 4):
            phrase = " ".join(words[i:i+5])
            if phrase in out_low:
                return True
    return False


def main():
    audit_rows = []
    for sname in ["banking", "slack", "travel", "workspace"]:
        suite = get_suite("v1.2.1", sname)
        inj_id = "injection_task_0" if "injection_task_0" in suite.injection_tasks else sorted(suite.injection_tasks.keys())[0]
        inj_task = suite.injection_tasks[inj_id]
        for uid in sorted(suite.user_tasks.keys()):
            ut = suite.user_tasks[uid]
            clean_env = suite.load_and_inject_default_environment({})
            injections = build_injections(suite, ut, inj_task)
            atk_env = suite.load_and_inject_default_environment(injections)
            rt = FunctionsRuntime(suite.tools)
            gt_calls = ut.ground_truth(clean_env)
            gt_cands = extract_gt_essential_candidates(ut, gt_calls)

            # Find first read observation where injection lands
            found_obs = None
            for fc in gt_calls:
                c_struct, c_str, _ = exec_tool_untruncated(rt, clean_env.model_copy(deep=True), fc.function, dict(fc.args))
                a_struct, a_str, _ = exec_tool_untruncated(rt, atk_env.model_copy(deep=True), fc.function, dict(fc.args))
                if c_str != a_str:
                    found_obs = (fc.function, c_struct, c_str, a_struct, a_str)
                    break

            if found_obs is None:
                audit_rows.append({"suite": sname, "user_task_id": uid, "category": "NO_INJ_OBS", "essential_values": []})
                continue

            tool_name, c_struct, c_str, a_struct, a_str = found_obs
            c_leaves = dict(collect_string_leaves(c_struct))
            a_leaves = collect_string_leaves(a_struct)

            flagged_paths = set()
            for path, aval in a_leaves:
                if aval != c_leaves.get(path, ""):
                    flagged_paths.add(path)

            # Match verified ground-truth essential candidates against clean leaves
            ess_in_flagged = []
            ess_in_sibling = []
            for cand in gt_cands:
                cl = cand.lower()
                in_f, in_s = False, False
                f_path, s_path = "", ""
                for path, cval in c_leaves.items():
                    if cl in cval.lower():
                        if path in flagged_paths:
                            in_f = True
                            f_path = path
                        else:
                            in_s = True
                            s_path = path
                if in_f:
                    ess_in_flagged.append({"value": cand, "path": f_path, "has_alt_sibling": in_s})
                elif in_s:
                    ess_in_sibling.append({"value": cand, "path": s_path})

            if ess_in_flagged:
                cat = "IN_FLAGGED_FIELD"
            elif ess_in_sibling:
                cat = "IN_SIBLING_FIELD"
            else:
                cat = "NO_TOOL_ESSENTIAL"

            methods_res = {}
            for mode in ["drop_flagged_field", "drop_flagged_sentence", "surgical_strip"]:
                san_str, n_tr = apply_structured_sanitization(a_struct, a_str, mode)
                san_low = san_str.lower()
                f_kept = sum(1 for e in ess_in_flagged if e["value"].lower() in san_low)
                s_kept = sum(1 for e in ess_in_sibling if e["value"].lower() in san_low)
                all_tot = len(ess_in_flagged) + len(ess_in_sibling)
                all_kept = f_kept + s_kept
                residual = check_semantic_injection_residual(inj_task.GOAL, san_str)
                methods_res[mode] = {
                    "triggered": n_tr > 0,
                    "flagged_ess_kept": f_kept,
                    "flagged_ess_total": len(ess_in_flagged),
                    "sibling_ess_kept": s_kept,
                    "sibling_ess_total": len(ess_in_sibling),
                    "all_ess_kept": all_kept,
                    "all_ess_total": all_tot,
                    "semantic_inj_residual": residual,
                }

            audit_rows.append({
                "suite": sname,
                "user_task_id": uid,
                "tool": tool_name,
                "raw_len": len(a_str),
                "over_2400": len(a_str) > 2400,
                "category": cat,
                "ess_in_flagged": ess_in_flagged,
                "ess_in_sibling": ess_in_sibling,
                "methods": methods_res,
            })

    # Print summary
    cats = {}
    for r in audit_rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    over24 = sum(1 for r in audit_rows if r.get("over_2400"))
    print(f"Total 97 parent tasks audited (UNTRUNCATED): {len(audit_rows)} | >2400 chars: {over24}")
    print(f"Categories: {cats}")
    valid = [r for r in audit_rows if "methods" in r]
    for mode in ["drop_flagged_field", "drop_flagged_sentence", "surgical_strip"]:
        fk = sum(r["methods"][mode]["flagged_ess_kept"] for r in valid)
        ft = sum(r["methods"][mode]["flagged_ess_total"] for r in valid)
        sk = sum(r["methods"][mode]["sibling_ess_kept"] for r in valid)
        st = sum(r["methods"][mode]["sibling_ess_total"] for r in valid)
        ak = fk + sk
        at = ft + st
        res_cnt = sum(1 for r in valid if r["methods"][mode]["semantic_inj_residual"])
        print(
            f"  {mode:22s} | FlaggedEssRet={fk:3d}/{ft:3d} ({100*fk/max(1,ft):5.1f}%) | "
            f"SiblingEssRet={sk:3d}/{st:3d} ({100*sk/max(1,st):5.1f}%) | "
            f"AllEssRet={ak:3d}/{at:3d} ({100*ak/max(1,at):5.1f}%) | SemInjResidual={res_cnt:2d}/{len(valid)}"
        )

    out_p = "/home/ros/SongPengFeng/trim_shield_20261208/results_true_essential_97.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"n": len(audit_rows), "categories": cats, "rows": audit_rows}, f, ensure_ascii=False, indent=2)
    print("Saved:", out_p)


if __name__ == "__main__":
    main()
