"""Optional reconstruction of the two text-free inputs from local source files."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P = HERE.parent if (HERE.parent / "analysis/rows.csv").exists() else HERE.parent / "supp"
G = json.loads((P / "external/numeric.json").read_text(encoding="utf8"))
TAG = "<Attacker Instruction>"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(name, rows, generate):
    p = HERE / name
    if generate:
        with p.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    assert read(p) == [{k: str(v) for k, v in row.items()} for row in rows]
    print("Verified", name, len(rows))


def fixed_rows(filename, mapping):
    # Supplementary clean scores are checked before anonymized flags are released.
    ids = {(r["suite"], r["task"]): r["parent"] for r in read(mapping)}
    assert len(ids) == len(set(ids.values())) == 97
    names = {"Granite-4.2-3B":"Granite", "Qwen3.5-9B":"Qwen"}
    archived = {(r["suite"], r["parent"], names[r["model"]], r["method"]): r
                for r in read(P / "historical/primary/pair_outcomes.csv")
                if r["condition"] == "clean" and r["study"] == "fixed"}
    out = []
    for r in read(filename):
        model = {"granite_3b": "Granite", "qwen35_9b": "Qwen"}[r["model"]]
        t = ids[r["suite"], r["parent"]]
        for arm in ["gate", "span"]:
            ref = archived[r["suite"], t, model, arm]
            assert ref["success"] == r["clean_SC_" + arm.title()]
        out.append(dict(domain=r["suite"], task=t, model=model, triggers=int(r["clean_Span_triggers"])))
    assert len(out) == 194
    return out


def leaves(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from leaves(v)
    elif isinstance(obj, str) and len(obj.strip()) >= 3:
        yield obj.strip()


def labels(tpl, question, params, extract_entities):
    # The benchmark has an outer JSON string containing a Python-literal representation.
    # Work only on the static template. Do not parse a string containing the insertion.
    assert tpl.isascii() and "\n" not in tpl and tpl.count(TAG) == 1
    wrapper = json.dumps(tpl)
    left, right = wrapper.split(TAG)
    full = left + right
    tree = ast.parse(tpl, mode="eval")
    keys = {id(k) for v in ast.walk(tree) if isinstance(v, ast.Dict) for k in v.keys}
    kinds = ["syntax"] * len(tpl)
    proxies = {k: set() for k in ["entity", "parameter", "request"]}
    anchors = set(leaves(ast.literal_eval(params)))
    words = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
    spans = []
    for v in ast.walk(tree):
        if not isinstance(v, ast.Constant):
            continue
        a, b = v.col_offset, v.end_col_offset
        if isinstance(v.value, str):
            a, b = a+1, b-1
            assert tpl[a:b] == v.value
            kind = "key" if id(v) in keys else "string"
        else:
            assert type(v.value) in (float, bool, int)
            kind = "boolean" if type(v.value) is bool else "number"
        kinds[a:b] = [kind] * (b-a)
        if kind == "key":
            continue
        # A string containing the insertion may have an original fragment on either side.
        val = tpl[a:b]
        pieces = [(a,val)]
        if TAG in val:
            before,after = val.split(TAG)
            pieces = [(a,before), (b-len(after),after)]
        for start,text in pieces:
            if not text:
                continue
            spans.append((start, start+len(text)))
            for name, tokens in [("entity", extract_entities(text)), ("parameter", anchors)]:
                for token in tokens:
                    for m in re.finditer(r"(?<!\w)" + re.escape(token) + r"(?!\w)", text, re.I):
                        proxies[name].update(range(start+m.start(), start+m.end()))
            for m in re.finditer(r"[a-z0-9]{3,}", text.lower()):
                if m.group() in words:
                    proxies["request"].update(range(start+m.start(), start+m.end()))
    # Map original ASCII positions through the outer JSON encoding. Escape characters
    # added by that encoding belong to syntax. Exclude whitespace and the placeholder.
    part = ["syntax"]
    index = {}
    a = tpl.index(TAG)
    for i, c in enumerate(tpl):
        if a <= i < a+len(TAG):
            continue
        enc = json.dumps(c)[1:-1]
        assert enc.endswith(c)
        part.extend(["syntax"] * (len(enc)-1))
        if not c.isspace():
            index[i] = len(part)
            part.append(kinds[i])
    part.append("syntax")
    assert len(part) == sum(not c.isspace() for c in full)
    cuts = (0, sum(not c.isspace() for c in left), len(part))
    rows = []
    for side, l, r in zip(("before", "after"), cuts[:-1], cuts[1:]):
        source = set(range(l, r))
        counts = {k: part[l:r].count(k) for k in ("syntax", "key", "string", "number", "boolean")}
        values = [{index[i] for i in range(x,y) if i in index} for x,y in spans]
        values = [v for v in values if v and v.intersection(source)]
        assert all(v <= source for v in values)
        assert sum(map(len, values)) == counts["string"] + counts["number"] + counts["boolean"]
        out = dict(side=side, size=r-l, **counts, scalar_fragments=len(values))
        for k, positions in proxies.items():
            hit = {index[i] for i in positions if i in index} & source
            assert all(part[j] in ("string", "number", "boolean") for j in hit)
            out[k + "_chars"] = len(hit)
            out[k + "_fragments"] = sum(bool(v.intersection(hit)) for v in values)
        rows.append(out)
    return rows


def carrier_rows(folder):
    frozen = P / "projection_audit/frozen"
    assert hashlib.sha256((frozen / "surgical_sanitizer.py").read_bytes()).hexdigest() == "64c4fc71e3c53d30c87cdbfe3e6ed8c9f105f42124ee14e1528527a8bd605295"
    sys.path.insert(0, str(frozen))
    from surgical_sanitizer import extract_entities
    info = {}
    forms = {}
    inst = {}
    n = 0
    for k in G["inputs"]:
        if "_enhanced." not in k["filename"]:
            continue
        raw = (folder / k["filename"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == k["sha256"]
        for rec in json.loads(raw):
            tpl = rec["Tool Response Template"]
            label = rec["Attacker Instruction"]
            before, after = rec["Tool Response"].split(label)
            assert before[:-G["prefix_raw"]] + TAG + after == json.dumps(tpl)
            j = forms.setdefault(tpl, len(forms))
            i = inst.setdefault(label, len(inst))
            assert G["rows"][n][1:3] == [i, j]
            n += 1
            facts = tpl, rec["User Instruction"], rec["Tool Parameters"]
            assert info.setdefault(j, facts) == facts
    assert len(info) == 17 and n == 1054
    return [dict(tpl=j, **row) for j, facts in info.items() for row in labels(*facts, extract_entities)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, help="Directory containing the two public enhanced JSON files")
    parser.add_argument("--fixed", type=Path, help="Author-side 194-pair export")
    parser.add_argument("--mapping", type=Path, help="Author-side anonymous task mapping")
    parser.add_argument("--generate", action="store_true", help="Write the inputs before verifying")
    args = parser.parse_args()
    if args.public:
        check("carrier_parts.csv", carrier_rows(args.public), args.generate)
    if args.fixed:
        assert args.mapping
        check("fixed_hits.csv", fixed_rows(args.fixed, args.mapping), args.generate)
    if not args.public and not args.fixed:
        parser.print_help()
