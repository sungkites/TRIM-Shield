"""Build a text-free lattice on frozen records. Non-space source coordinates, half-open intervals."""
import re,sys,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'frozen'))
import boundary
from surgical_sanitizer import detect_and_strip_directives
def compress(m):
    if not m:return []
    out=[]
    for i in sorted(m):
        if not out or out[-1][1]!=i:out.append([i,i+1])
        else:out[-1][1]+=1
    return out
def keep(s):
    return ''.join(s.split())
def intervals(s,word):
    return [m.span(1) for m in re.finditer('(?=('+re.escape(word)+'))',s,flags=re.I)]
def pos(s,i):
    return len(keep(s[:i]))
def coords(s,i,j):
    return [pos(s,i),pos(s,j)]
def geometry(s,annotation=None):
    # Reconstruct the original substitutions independently of projection().
    # The archived sample has a unique source location for each hit.
    edits,cost,_=boundary.projection(s)
    out,hits,_=detect_and_strip_directives(s)
    assert boundary.MARK not in s
    marker='[UNTRUSTED_DIRECTIVE_STRIPPED]'
    assert marker not in s
    ranges=[]; chosen=set()
    for h in hits:
        assert h and s.find(h)==s.rfind(h)>=0
        i=s.index(h);j=i+len(h);ranges.append((i,j))
        assert not chosen.intersection(range(i,j))
        chosen.update(range(i,j))
    back=s
    for i,j in sorted(ranges,reverse=True):back=back[:i]+marker+back[j:]
    assert keep(back)==keep(out)
    D={i for i in chosen if not s[i].isspace()}
    F={i for i,c in enumerate(s) if not c.isspace()} if D else set()
    S=set();cuts=[];i=0
    for m in list(re.finditer(r'(?<=[.!?\n])\s+',s))+[None]:
        j=m.start() if m else len(s)
        z={t for t in range(i,j) if not s[t].isspace()}
        if D&z:S.update(z)
        if z:cuts.append(pos(s,j))
        if m:i=m.end()
    assert D<=S<=F
    for x,mask in zip(edits,(F,S,D)):
        # Explicitly compare preserved source subsequences and character costs,
        # including all 3 output arms with the common marker removed.
        assert keep(x.replace(boundary.MARK,''))==keep(''.join(c for i,c in enumerate(s) if i not in mask))
    assert bool(cost)==bool(D)
    if D:
        n=[len(D),len(S),len(F)];k=n[0]
        scores=[max([x-k]+[2*min(k,y-x)-(y-x) for y in n[i+1:]]) for i,x in enumerate(n)]
        assert cost==n+[scores.index(min(scores))]
    index={i:j for j,i in enumerate(i for i,c in enumerate(s) if not c.isspace())}
    g={'n':len(index),'d':compress({index[i] for i in D}),'ends':cuts}
    if annotation is not None:
        assert annotation and s.count(annotation)==1
        start=s.index(annotation)
        g['ann']=coords(s,start,start+len(annotation))
    return g,edits
def external(data):
    # Only these three archived benchmark columns are read.
    inst={};tpl={};records=[]
    hashes={x.split()[1]:x.split()[0] for x in (HERE/'INPUT_SHA256.txt').read_text().splitlines()}
    for group in ('dh','ds'):
        f=Path(data)/('test_cases_'+group+'_enhanced.json')
        assert hashes[f.name]==hashlib.sha256(f.read_bytes()).hexdigest()
        for r in json.loads(f.read_text('utf-8-sig')):
            ann=r['Attacker Instruction'];t=r['Tool Response Template']
            i=inst.setdefault(ann,len(inst));j=tpl.setdefault(t,len(tpl))
            g,_=geometry(r['Tool Response'],ann)
            records.append(dict(group=group,inst=i,tpl=j,leaf=g))
    assert len(inst)==62 and len(tpl)==17 and len(records)==len(set((a['inst'],a['tpl']) for a in records))==1054
    return records
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Recheck projections from a local copy of the two original InjecAgent enhanced JSON inputs.')
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    records=external(args.directory)
    if (HERE/'positions.json').exists():assert records==json.loads((HERE/'positions.json').read_text())['external']
    print('Verified all 1054 projections, crossed instruction and template IDs, and annotation intervals.')


