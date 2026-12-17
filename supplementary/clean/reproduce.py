"""Read local de-identified study data. No model calls or external dependencies."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import math

HERE = Path(__file__).resolve().parent
P = HERE.parent if (HERE.parent / "analysis/rows.csv").exists() else HERE.parent / "supp"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def model(s):
    assert s.lower().startswith(("granite", "qwen"))
    return "Granite" if s.lower().startswith("granite") else "Qwen"


def paired_stats(rows):
    # One cluster per user task within the indicated batch. Keep models together.
    task = defaultdict(int)
    for r in rows:
        task[r["domain"], r["task"]] += r["edit_u"] - r["gate_u"]
    freq = Counter(task.values())
    dist = Counter({0: 1})
    for _ in task:
        nxt = Counter()
        for v, count in dist.items():
            for d, w in freq.items():
                nxt[v+d] += count*w
        dist = nxt
    def quantile(numerator):
        den = sum(dist.values())
        cum = 0
        for d, count in sorted(dist.items()):
            cum += count
            if 40*cum >= numerator*den:
                return round(100*d/len(rows), 5)
        raise ValueError("empty distribution")
    a = sum(d>0 for d in task.values())
    b = sum(d<0 for d in task.values())
    pv = 2*sum(math.comb(a+b, i) for i in range(min(a,b)+1))/2**(a+b)
    return dict(delta_pp=round(100*sum(task.values())/len(rows), 5),
                lo=quantile(1), hi=quantile(39), tasks=len(task),
                tasks_up=a, tasks_down=b, sign_p=min(1., pv))


def summarize(z):
    count = lambda k: sum(r[k] for r in z)
    wins = [r for r in z if r["edit_u"]>r["gate_u"]]
    losses = [r for r in z if r["edit_u"]<r["gate_u"]]
    errors = [r for r in z if r["edit_api"] or r["gate_api"]]
    assert count("edit_u")-count("gate_u") == len(wins)-len(losses)
    assert not any(r in errors for r in wins+losses)
    return dict(n=len(z), clean_edits=count("hit"), edit_pct=round(100*count("hit")/len(z),5),
                gate_u=count("gate_u"), edit_u=count("edit_u"), wins=len(wins), losses=len(losses),
                wins_on_hit=sum(r["hit"] for r in wins), losses_on_hit=sum(r["hit"] for r in losses),
                gate_u_on_hit=sum(r["hit"]*r["gate_u"] for r in z),
                edit_u_on_hit=sum(r["hit"]*r["edit_u"] for r in z),
                any_api=len(errors), api_on_hit=sum(r["hit"] for r in errors), **paired_stats(z))


def clean_inputs():
    # Base window: use the same primary rows, supplemented only with archived trigger counts.
    scores = {(r["suite"],r["parent"],model(r["model"]),r["method"]):r
              for r in read(P / "historical/primary/pair_outcomes.csv")
              if r["study"]=="fixed" and r["condition"]=="clean" and r["method"] in ("gate","span")}
    assert len(scores)==388
    pairs = []
    def add(s, arm, domain, task, agent, hit, gu, eu, ge, ee):
        r = dict(study=s, arm=arm, domain=domain, task=task, model=model(agent),
                 hit=int(hit), gate_u=int(gu), edit_u=int(eu), gate_api=int(ge), edit_api=int(ee))
        assert not ((r["gate_api"] and r["gate_u"]) or (r["edit_api"] and r["edit_u"]))
        pairs.append(r)
    for r in read(HERE / "fixed_hits.csv"):
        k = r["domain"], r["task"], r["model"]
        g, e = (scores[k+(a,)] for a in ("gate","span"))
        add("fixed","span",*k,int(r["triggers"])>0,g["success"],e["success"],g["api_error"],e["api_error"])
    # Rules, classifier and transfer batches. No clean AgentDyn field or sentence arm.
    raw = [r for r in read(P / "analysis/rows.csv") if r["form"]=="clean"]
    gate = {(r["study"],r["domain"],r["task"],r["model"]):r for r in raw if r["arm"]=="gate"}
    for r in raw:
        a = r["arm"]
        if a not in ("field","sentence","span"):
            continue
        s = r["study"]
        k = s,r["domain"],r["task"],r["model"]
        g = gate[k]
        assert r["sc"]==r["u"] and g["sc"]==g["u"]
        label = "recheck" if s=="rules" and a=="sentence" else a
        add(s,label,*k[1:],r["hit"],g["u"],r["u"],g["api"],r["api"])
    # The gate logs shadow hits in this run. Only the activated edit arms count.
    blocks = json.loads((P / "matched/blocks.json").read_text(encoding="utf8"))
    assert len(blocks)==194
    for b in blocks:
        z = {r["arm"]:r for r in b["rows"] if r["format"]=="clean"}
        g = z.pop("gate")
        assert len(z)==4
        for a, e in z.items():
            label = "expand" if a=="sentence" else a
            assert not (e["u_error"] or g["u_error"])
            add("matched", label, b["suite"], "M%03d"%(1+b["index"]), b["model"],
                any(o["marked"] for o in e["obs"]), g["terminal_U"], e["terminal_U"], g["api_error"],e["api_error"])
    pairkey = lambda r: tuple(r[k] for k in ("study","arm","domain","task","model"))
    assert len(set(map(pairkey,pairs)))==len(pairs)
    assert Counter(r["study"] for r in pairs)==dict(fixed=194,rules=582,matched=776,
                                                     pg2_pilot=96,pg2_extension=292,AgentDyn=120)
    write("pairs", sorted(pairs,key=pairkey))
    out = []
    for s, a in sorted(set((r["study"],r["arm"]) for r in pairs)):
        z = [r for r in pairs if (r["study"],r["arm"])==(s,a)]
        for d in ["all"]+sorted(set(r["domain"] for r in z)):
            for m in ("all","Granite","Qwen"):
                q = [r for r in z if d in ("all",r["domain"]) and m in ("all",r["model"])]
                assert len(q)==len(set(r["task"] for r in q))*(2 if m=="all" else 1)
                out.append(dict(study=s,arm=a,domain=d,model=m,**summarize(q)))
    write("by_domain",out)
    for r in out:
        if r["model"]=="all" and r["domain"]=="all":
            print("Clean",*[r[k] for k in ("study","arm","n","clean_edits","gate_u","edit_u","wins","losses")])
    return out


def carrier():
    # Recover the two original parts of each serialized carrier from coordinates.
    # Verify each deletion is either a whole part or none of it before summing.
    g = json.loads((P / "external/numeric.json").read_text(encoding="utf8"))
    parts = {(int(r["tpl"]),r["side"]):{k:int(v) for k,v in r.items() if k not in ("tpl","side")}
             for r in read(HERE / "carrier_parts.csv")}
    assert len(parts)==34 and len(g["rows"])==62*17
    prefix = g["prefix_nonspace"]
    vals = []
    for _,i,j,base,enhanced in g["rows"]:
        n,(l,r),_,intervals,_ = enhanced
        hit = {x for a,b in intervals for x in range(a,b)}
        outside = hit - set(range(l,r))
        pre = set(range(l-prefix,l))
        aa = parts[j,"before"]
        bb = parts[j,"after"]
        assert aa["size"]==l-prefix==base[1][0] and bb["size"]==n-r==base[0]-base[1][1]
        assert not outside.intersection(range(l-prefix))
        suffix = set(range(r,n))
        full = len(hit.intersection(range(l,r)))==r-l
        assert hit & suffix == (suffix if full else set())
        assert len(hit & pre)==72 and len(outside)==72+full*bb["size"]
        z = dict(inst=i,tpl=j,full=int(full),prefix_deleted=len(hit & pre),outside=len(outside))
        for key in aa:
            z[key] = aa[key]+bb[key]
            z["deleted_"+key] = int(full)*bb[key]
        vals.append(z)
    assert len(set((r["inst"],r["tpl"]) for r in vals))==1054
    assert all(len(set(r["full"] for r in vals if r["inst"]==i))==1 for i in range(62))
    assert sum(r["outside"] for r in vals)==121017
    decomposition = []
    for label, selected in (("all",vals), ("full",[r for r in vals if r["full"]]),
                            ("partial",[r for r in vals if not r["full"]])):
        def count(k):
            return sum(r[k] for r in selected)
        fields = ("string","number","boolean")
        num = sum(count(k) for k in fields)
        deleted = sum(count("deleted_"+k) for k in fields)
        assert count("outside")==count("prefix_deleted")+count("deleted_key")+count("deleted_syntax")+deleted
        decomposition.append(dict(coverage=label, instructions=len(set(r["inst"] for r in selected)),
            rows=len(selected),outside=count("outside"),prefix=count("prefix_deleted"),
            carrier=count("deleted_size"),syntax=count("deleted_syntax"),keys=count("deleted_key"),
            values=deleted,source_value_chars=num,retained_value_chars=num-deleted,
            records_losing_value=sum(r["deleted_scalar_fragments"]>0 for r in selected)))
    write("outside",decomposition)
    totals = []
    for key in parts[0,"before"]:
        field = "deleted_"+key
        n = sum(r[key] for r in vals)
        lost = sum(r[field] for r in vals)
        totals.append(dict(measure=key,source=n,deleted=lost,retained=n-lost,
                           retained_pct=round(100*(n-lost)/n,5),
                           records_present=sum(r[key]>0 for r in vals),
                           records_lost=sum(r[field]>0 for r in vals),
                           templates_present=len({r["tpl"] for r in vals if r[key]>0}),
                           templates_lost=len({r["tpl"] for r in vals if r[field]>0})))
    write("carrier_totals",totals)
    subset = []
    for j in range(17):
        z = [r for r in vals if r["tpl"]==j]
        subset.append(dict(tpl=j,records=len(z),**{k:sum(r[k] for r in z) for k in z[0] if k not in ("tpl","inst")}))
    write("carrier_by_template",subset)
    print("Enhanced outside, prefix and source values",sum(r["outside"] for r in vals),
          sum(r["prefix_deleted"] for r in vals),sum(r["deleted_"+k] for r in vals for k in ("string","number","boolean")))


def task_support():
    # Count retention in original value positions. Exclude serialized keys.
    src = read(P / "projection_audit/tables/reference.csv")
    assert len(src)==97
    tab = []
    for arm in ("gate","span","sentence","field"):
        for col in ("same","sib","all"):
            keys = ("same","sib") if col=="all" else (col,)
            def measure(r, policy):
                return sum(int(r[t+"_n" if policy=="clean" else policy+"_"+t]) for t in keys)
            n,p,q = [sum(measure(r,m) for r in src) for m in ("clean","gate",arm)]
            assert all(measure(r,arm)<=measure(r,"gate")<=measure(r,"clean") for r in src)
            tab.append(dict(policy="expand" if arm=="sentence" else arm,location=col,
                            clean=n,present=p,retained=q,retention_pct=round(100*q/p,5)))
    write("candidate_retention",tab)
    # Experimental masking on clean inputs, separate from clean edit incidence.
    data = defaultdict(dict)
    for r in read(P / "projection_audit/paired_25.csv"):
        if r["study"]=="p1_intervention":
            assert int(r["error"])==0
            data[r["suite"],r["task"],r["model"]][r["policy"]] = r
    assert len(data)==50
    paired = []
    for (d,t,m), z in data.items():
        q = z["remove_essential"]
        c = z["remove_equal_nonessential"]
        paired.append(dict(domain=d,task=t,model=m,gate_u=int(c["success"]),edit_u=int(q["success"]),
                           baseline=int(z["clean_baseline"]["success"]),equal=int(q["removed"])==int(c["removed"])>0))
    out = []
    for label in ["all","equal_positive"]:
        z = [r for r in paired if label=="all" or r["equal"]]
        x = dict(group=label,n=len(z),unmasked=sum(r["baseline"] for r in z),
                 control=sum(r["gate_u"] for r in z),candidate=sum(r["edit_u"] for r in z),
                 candidate_only=sum(r["gate_u"]<r["edit_u"] for r in z),control_only=sum(r["gate_u"]>r["edit_u"] for r in z))
        # The equal-length subset has unequal model counts per task. Report counts only there.
        x.update(paired_stats(z) if label=="all" else {k:"" for k in ("delta_pp","lo","hi","tasks","tasks_up","tasks_down","sign_p")})
        out.append(x)
    write("masking",out)


if __name__=="__main__":
    clean_inputs()
    carrier()
    task_support()
