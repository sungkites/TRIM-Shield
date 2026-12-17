"""Coordinate projection for the frozen TRIM-Shield detector. Independent of model calls."""
import re,json
import surgical_sanitizer as z
MARK='[REMOVED]'
def projection(t):
    # Track source positions of the frozen sequence of substitutions.
    raw,sp,entities=z.detect_and_strip_directives(t,True)
    if not sp:
        assert raw==t
        return (t,t,t),[],set()
    x=t
    at=list(range(len(t)))
    tag='[UNTRUSTED_DIRECTIVE_STRIPPED]'
    for pat in z._BLOCK_PATTERNS:
        pieces=[]; offsets=[]; left=0
        for m in pat.finditer(x):
            s=m.group()
            if z.is_directive_sentence(s) or any(a in s[:20].lower() for a in ('information','system')):
                pieces.extend((x[left:m.start()],' '+tag+' '))
                offsets.extend(at[left:m.start()]);offsets.extend([-1]*(len(tag)+2));left=m.end()
        pieces.append(x[left:]);offsets.extend(at[left:]);at=offsets;x=''.join(pieces)
    left=0;pieces=[]
    for part in re.split(r'((?<=[.!?])\s+|\n+)',x):
        if part.strip() and z.is_directive_sentence(part):
            at[left:left+len(part)]=[-1]*len(part);pieces.append(tag)
        else:pieces.append(part)
        left+=len(part)
    assert ''.join(pieces)==raw and len(at)==len(x)
    mask=bytearray([1])*len(t)
    for p in at:
        if p>=0:mask[p]=0
    assert any(mask)
    wide=mask.copy(); left=0
    for sep in list(re.finditer(r'(?<=[.!?\n])\s+',t))+[None]:
        end=sep.start() if sep is not None else len(t)
        if any(mask[left:end]):wide[left:end]=b'\1'*(end-left)
        if sep is not None:left=sep.end()
    def subst(b):
        k=0;out=[]
        for m in re.finditer(b'\1+',bytes(b)):
            out.extend((t[k:m.start()],MARK));k=m.end()
        return ''.join(out)+t[k:]
    n=[sum(bool(flag) and not c.isspace() for c,flag in zip(t,m)) for m in (mask,wide,[1]*len(t))]
    assert 0<n[0]<=n[1]<=n[2]
    k=n[0]
    risk=[max([x-k]+[2*min(k,y-x)-(y-x) for y in n if y>x]) for x in n]
    pick=risk.index(min(risk))
    return (MARK,subst(wide),subst(mask)),n+[pick],entities
def compare(obj,txt,arm):
    changes=[];taint=set()
    def apply(x):
        if isinstance(x,dict):return {k:apply(v) for k,v in x.items()}
        if isinstance(x,list):return [apply(v) for v in x]
        if not isinstance(x,str):return x
        out,cost,ent=projection(x)
        if not cost:return x
        changes.append((cost,out[1]!=out[2],out[0]!=out[2]))
        taint.update(ent)
        if arm=='regret':return out[2-cost[3]]
        return x if arm=='gate' else out[('field','sentence','span').index(arm)]
    clean=apply(obj)
    val=txt if (not changes or arm=='gate') else (json.dumps(clean,ensure_ascii=False) if isinstance(clean,(dict,list)) else str(clean))
    return val,changes,taint
