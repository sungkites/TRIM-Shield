"""Paired text diagnostics for the original redetection baseline and fixed expansion."""
import re,json,collections
from geometry import boundary
from surgical_sanitizer import detect_and_strip_directives as detect
from policy import drop_sentences_with_hits
MARK=boundary.MARK
CUT=r'(?<=[.!?\n])\s+'
def reevaluate(t,mode,counter=None):
    # Retain the provided baseline behavior when explicitly requested.
    if mode=='fixed':return boundary.projection(t)[0][1]
    if mode=='old':return drop_sentences_with_hits(t)[0]
    if mode=='marker':
        assert '[SENTENCE_DROPPED]' not in t
        return drop_sentences_with_hits(t)[0].replace('[SENTENCE_DROPPED]',MARK)
    if not detect(t,False)[1]:return t
    # Use the same full-string trigger, old chunk separator and per-chunk detector as the baseline.
    # Keep existing delimiters exactly in the source (no join with single space).
    ranges=[];i=0
    for m in list(re.finditer(CUT,t))+[None]:
        j=m.start() if m else len(t)
        if detect(t[i:j],False)[1]:ranges.append((i,j))
        if m:i=m.end()
    if counter is not None:
        counter['hit']+=1
        counter['fallback']+=int(not ranges)
        counter['hit_disagreement']+=int(not detect(t,True)[1])
    if not ranges:
        if mode=='keep_fallback':return reevaluate(t,'marker')
        if mode=='no_fallback':return t
        if mode=='project_fallback':return reevaluate(t,'fixed')
        raise KeyError(mode)
    out=t
    for i,j in reversed(ranges):out=out[:i]+MARK+out[j:]
    return out
def check_modes(obj):
    count=collections.Counter()
    vals={}
    for mode in ['old','marker','keep_fallback','no_fallback','project_fallback','fixed']:
        def walk(o):
            if isinstance(o,dict):return {k:walk(v) for k,v in o.items()}
            if isinstance(o,list):return [walk(v) for v in o]
            if isinstance(o,str):
                if mode=='keep_fallback':
                    count['full_disagreement']+=int(bool(detect(o,True)[1])!=bool(detect(o,False)[1]))
                return reevaluate(o,mode,count if mode=='keep_fallback' else None)
            return o
        u=walk(obj)
        vals[mode]=json.dumps(u,ensure_ascii=False) if isinstance(u,(dict,list))else str(u)
    return vals,dict(count)

