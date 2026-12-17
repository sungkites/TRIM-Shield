"""Recompute projected edit costs from archived interval geometry. Python 3.10+, no network."""
import csv,json,sys,hashlib,itertools,math
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
from statistics import median
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tables'
LABELS=('span','sentence','field')
K=(0,Q(1,4),Q(1,2),1,2,'inf')
def write(f,rows):
    with (OUT/f).open('w',newline='',encoding='utf8') as o:
        w=csv.DictWriter(o,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ranges(xs):return {j for a,b in xs for j in range(a,b)}
def project(leaf):
    n,d,ends=leaf['n'],ranges(leaf['d']),leaf['ends']
    assert ends==sorted(set(ends)) and (ends[-1] if ends else 0)==n
    if not d:return [set(),set(),set()]
    s=set()
    for i,j in zip([0]+ends,ends):
        if not d.isdisjoint(range(i,j)):s.update(range(i,j))
    f=set(range(n))
    assert d<=s<=f
    return [d,s,f]
def minimax(n,w,a):
    if n[0]==0:return 0,0,0
    k=n[-1] if a=='inf' else int(a*n[0])
    r=[max([0,u-n[0]]+[(1+w)*min(k,v-u)-(v-u) for v in n[i+1:]]) for i,u in enumerate(n)]
    return r.index(min(r)),k,min(r)
def check():
    # Exhaustively check worst-regret formula for every nested 3-choice set up to 8 positions.
    checks=0
    for f in range(1,9):
        for d in range(1,f+1):
            for s in range(d,f+1):
                n=[d,s,f]
                for w,a in itertools.product((1,4),K):
                    choice,k,upper=minimax(n,w,a)
                    targets=[{j for j in range(f) if bits>>j&1} for bits in range(2**f)]
                    losses=[[len(set(range(x))-t)+w*len(t-set(range(x))) for x in n] for t in targets if len(t-set(range(d)))<=k]
                    worst=[max(L[i]-min(L) for L in losses) for i in range(3)]
                    assert choice==worst.index(min(worst)) and upper==min(worst)
                    checks+=1
    return checks
def ext_row(e):
    g=e['leaf'];D,S,F=project(g);A=ranges([g['ann']]) if 'ann'in g else set()
    assert A<=set(range(g['n']))
    r={k:v for k,v in e.items() if k!='leaf'}
    r.update(n=g['n'],trigger=int(bool(D)),annotated=len(A),sameD_S=int(D==S))
    for name,m in zip(LABELS,[D,S,F]):
        for label,v in [('size',len(m)),('overlap',len(m&A)),('outside',len(m-A)),('miss',len(A-m)),('full',int(A<=m)),('partial',int(bool(A&m) and not A<=m))]:
            r[name+'_'+label]=v
    return r
def sensitivity(z,w,a):
    counts=Counter();bad_i=set();bad_t=set();over_i=set();over_t=set()
    for x in z:
        n=[x[q+'_size'] for q in LABELS]
        pick,k,r=minimax(n,w,a)
        choice=LABELS[pick]
        counts[choice if n[0] else 'pass']+=1
        valid=x['span_miss']<=k
        counts['valid']+=int(valid)
        loss=[x[q+'_outside']+w*x[q+'_miss'] for q in LABELS]
        regret=loss[pick]-min(loss)
        assert not valid or regret<=r
        if not valid:bad_i.add(x['inst']);bad_t.add(x['tpl'])
        if regret>r:over_i.add(x['inst']);over_t.add(x['tpl'])
        counts['bound_violated']+=int(regret>r)
        counts['outside']+=x[choice+'_outside']
        counts['miss']+=x[choice+'_miss']
        counts['full']+=x[choice+'_full']
        counts['loss']+=loss[pick]
        counts['oracle']+=min(loss)
        counts['regret']+=regret
        counts['bound_sum']+=r
        counts['optimal']+=int(regret==0)
        counts['worst_regret']=max(counts['worst_regret'],regret)
        counts['worst_bound']=max(counts['worst_bound'],r)
    return dict(w=w,k_over_D=str(a),n=len(z),invalid_instructions=len(bad_i),invalid_templates=len(bad_t),violating_instructions=len(over_i),violating_templates=len(over_t),**{k:counts[k] for k in ('pass','span','sentence','field','valid','bound_violated','outside','miss','full','loss','oracle','regret','bound_sum','optimal','worst_regret','worst_bound')})
def fixed(z,q):
    return dict(n=len(z),edited=sum(x[q+'_size']>0 for x in z),annotated=sum(x['annotated'] for x in z),**{t:sum(x[q+'_'+t]for x in z)for t in ('size','overlap','outside','miss','full','partial')})
def threshold(z):
    delta=sum(x['field_outside']-x['span_outside']for x in z)
    gain=sum(x['span_miss']-x['field_miss'] for x in z)
    return Q(delta,gain) if gain else None
def profile(z):
    h=Counter()
    a=sum(x['span_outside']for x in z)
    b=sum(x['span_miss']for x in z)
    for x in z:
        assert x['sameD_S'] and x['field_miss']==0
        if x['span_miss']:
            h[threshold([x])]+=x['span_miss']
    L=[]
    cuts=sorted(h)
    m=0
    for lo,hi in zip([None]+cuts,cuts+[None]):
        if lo!=None:
            a+=int(lo*h[lo]);b-=h[lo]
            m+=sum(threshold([r])==lo for r in z)
        L.append(dict(from_w_exclusive=str(lo) if lo is not None else '0 inclusive',through_w_inclusive=str(hi) if hi is not None else 'inf',narrow=len(z)-m,field=m,outside=a,miss=b))
    for w in [0,1,4,10,12,100]:
        y=next(y for y in L if y['through_w_inclusive']=='inf' or Q(y['through_w_inclusive'])>=w)
        assert y['outside']+w*y['miss']==sum(min(x['field_outside'],x['span_outside']+w*x['span_miss'])for x in z)
    return L
def candidate(occ,masks):
    return any(masks[k].isdisjoint(range(i,j)) for k,i,j in occ)
def ref_row(e):
    r={k:e[k]for k in ['suite','task','location']}
    lattice=[project(x) for x in e['leaves']]
    orig=[project(x) for x in e['original']]
    r.update(same_n=len(e['same']),sib_n=len(e['sibling']),changed=len(e['changed']),has_goal=len(e['goal']),any_clean_edit=int(any(x[0]for x in orig)))
    empty=[set() for _ in lattice]
    for q,masks in [('gate',empty)]+[(q,[m[i] for m in lattice])for i,q in enumerate(LABELS)]:
        r[q+'_deleted']=sum(map(len,masks))
        r[q+'_trace']=int(candidate(e['trace'],masks))
        r[q+'_same']=sum(candidate(x,masks) for x in e['same'])
        r[q+'_sib']=sum(candidate(x,masks) for x in e['sibling'])
        r[q+'_goal_remainder']=sum(len(set(range(i,j))-masks[t]) for t,i,j in e['goal'])
        r[q+'_joint']=int((r['same_n']+r['sib_n'])>0 and not r[q+'_trace'] and r[q+'_same']+r[q+'_sib']==r['same_n']+r['sib_n'])
        r[q+'_serial_trace'],r[q+'_serial_same'],r[q+'_serial_sib']=e['serial'][q]
        r[q+'_serial_joint']=int((r['same_n']+r['sib_n'])>0 and not r[q+'_serial_trace'] and r[q+'_serial_same']+r[q+'_serial_sib']==r['same_n']+r['sib_n'])
    for i,q in enumerate(LABELS):r[q+'_clean_deleted']=sum(len(x[i]) for x in orig)
    return r
def ref_sens(recs,w,a):
    c=Counter()
    for e in recs:
        for setting in ('leaves','original'):
            masks=[]
            for g in e[setting]:
                lattice=project(g)
                p,k,u=minimax(list(map(len,lattice)),w,a)
                masks.append(lattice[p])
                c[setting+'_'+(LABELS[p] if lattice[0] else 'pass')]+=1
            c[setting+'_deleted']+=sum(map(len,masks))
            if setting=='leaves':
                c['same']+=sum(candidate(x,masks) for x in e['same'])
                c['sib']+=sum(candidate(x,masks) for x in e['sibling'])
                c['trace']+=int(candidate(e['trace'],masks))
    return dict(w=w,k_over_D=str(a),**{k:c[k]for k in [p+'_'+q for p in ('leaves','original')for q in ('pass','span','sentence','field','deleted')]+['same','sib','trace']})
def main():
    OUT.mkdir(exist_ok=True)
    import sys
    sys.path.insert(0,str(ROOT/'frozen'))
    import policy, boundary
    content=(ROOT/'INPUT_SHA256.txt').read_text().splitlines()
    digests={x.split()[1]:x.split()[0]for x in content}
    for f in ['surgical_sanitizer.py','cgvr_gate.py','pic_compiler.py','boundary.py']:
        assert hashlib.sha256((ROOT/'frozen'/f).read_bytes()).hexdigest()==digests[f]
    assert policy.default_gate().enforce_arg_binding==False
    assert len(boundary.z._DIRECTIVE_CUES)==10 and len(boundary.z._BLOCK_PATTERNS)==3
    src=json.loads((ROOT/'positions.json').read_text())
    x=[ext_row(e) for e in src['external']];c=[ext_row(e) for e in src['controls']]
    assert len(x)==len(set((z['inst'],z['tpl'])for z in x))==17*62 and len(c)==64
    assert not any(r['trigger']for r in c)
    assert all(row['sameD_S'] and row['trigger'] for row in x)
    write('external.csv',x)
    allsets=[('enhanced',x),('dh',[z for z in x if z['group']=='dh']),('ds',[z for z in x if z['group']=='ds']),('controls',c)]
    baseline=[dict(panel=p,edit=q,**fixed(z,q)) for p,z in allsets for q in LABELS]
    for row in baseline:
        if row['panel']=='controls':row['full']='';row['partial']=''
    write('fixed.csv',baseline)
    assert len({r['id']for r in src['controls']})==17
    write('clean.csv',[{'control':i,'id':g['id'],'n':r['n'],'trigger':r['trigger']}for i,(r,g) in enumerate(zip(c,src['controls']))])
    w_rows=[]
    for w in (0,1,4,10,12,100):
        calc=[]
        for y in x:
            loss=[y[q+'_outside']+w*y[q+'_miss'] for q in LABELS]
            calc.append(LABELS[loss.index(min(loss))])
        for strategy in ('pass','span','sentence','field','label_oracle'):
            choices=calc if strategy=='label_oracle' else [strategy]*len(x)
            outside=sum(y[q+'_outside'] for q,y in zip(choices,x) if q!='pass')
            miss=sum(y[q+'_miss'] if q!='pass' else y['annotated'] for q,y in zip(choices,x))
            w_rows.append(dict(w=w,policy=strategy,**{q:choices.count(q) for q in ('pass',)+LABELS},outside=outside,miss=miss,loss=outside+w*miss))
    write('fixed_oracle.csv',w_rows)
    print('fixed totals',fixed(x,'span'),fixed(x,'field'))
    sweep=[sensitivity(x,w,a) for w,a in itertools.product((1,4),K)]
    write('sensitivity.csv',sweep)
    for line in sweep:print('regret',line)
    curves=profile(x)
    write('optimal_with_labels.csv',curves)
    out=[]
    for unit in ('inst','tpl'):
        for i in sorted(set(e[unit] for e in x)):
            z=[e for e in x if e[unit]==i]
            assert len(z)==(17 if unit=='inst' else 62)
            if unit=='inst':assert len(set((r['span_miss'],r['span_overlap'])for r in z))==1
            out.append(dict(unit=unit,id=i,**fixed(z,'span'),crossover=str(threshold(z)),leave_one_out=str(threshold([e for e in x if e[unit]!=i])),field_outside=sum(e['field_outside'] for e in z)))
    write('groups.csv',out)
    print('switch cost',threshold(x),float(threshold(x)),len(curves),curves[0],curves[-1])
    for unit in ('inst','tpl'):
        z=[r for r in out if r['unit']==unit]
        print(unit,Counter(v['full'] for v in z), min(float(Q(v['leave_one_out'])) for v in z),max(float(Q(v['leave_one_out']))for v in z))
    refs=[ref_row(e) for e in src['refs']]
    write('reference.csv',refs)
    z=[ref_sens(src['refs'],w,a)for w,a in itertools.product((1,4),K)]
    write('reference_sensitivity.csv',z)
    print('ref w=1 a=1',z[3])
    totals=[]
    for g,f in [('all',lambda r:True),('same',lambda r:r['same_n']>0),('sibling',lambda r:r['same_n']==0 and r['sib_n']>0),('any',lambda r:r['same_n']+r['sib_n']>0)]:
        r=[x for x in refs if f(x)]
        line=dict(group=g,n=len(r),**{k:sum(x[k]for x in r)for k in r[0]if type(r[0][k])==int})
        totals.append(line)
    write('reference_totals.csv',totals)
    import contrasts
    contrasts.check_refs(src['refs'],refs,write)
    contrasts.paired(src['refs'],ROOT,write)
    print('ref all',totals[0])
    print('ref any',totals[3])
    print('verified minimax policies and worst regret in',check(),'small nested cases')
if __name__=='__main__':main()


