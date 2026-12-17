"""Original candidate extraction functions. Labels denote candidate values only."""
import inspect, re
from typing import Any, List, Tuple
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
