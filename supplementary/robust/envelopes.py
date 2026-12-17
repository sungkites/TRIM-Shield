"""Offline stress test on de-identified paired simulator outcomes. No input generation."""
from pathlib import Path
from collections import defaultdict
import math,itertools,csv
import numpy as np
P=Path(__file__).resolve().parent
def save(name,rows):
    with (P/name).open('w',newline='',encoding='utf8') as fh:
        w=csv.DictWriter(fh,list(rows[0]));w.writeheader();w.writerows(rows)
def ci(d):
    # Exact empirical bootstrap of integer sums per user, with 2 agents kept together.
    a=np.array(d,dtype=int); mn=int(a.min());pm=np.bincount(a-mn)/len(a);q=np.ones(1)
    for _ in a:q=np.convolve(q,pm)
    return [round((np.searchsorted(np.cumsum(q),f)+mn*len(a))*50/len(a),3) for f in [.025,.975]]
data=list(csv.DictReader((P.parent/'analysis/rows.csv').open(encoding='utf-8-sig')))
out=[];contr=[];bands=[]
for study,K in [('rules',4),('pg2_extension',4),('rules',5)]:
    rec=[r for r in data if r['study']==study and r['form']!='clean' and (K==5 or r['form']!='original')]
    arms=sorted(set(r['arm'] for r in rec))
    tasks=sorted(set(r['task'] for r in rec))
    models=sorted(set(r['model'] for r in rec))
    forms=sorted(set(r['form'] for r in rec))
    assert len(forms)==K and len(models)==2
    z={(r['task'],r['model'],r['form'],r['arm']):r for r in rec}
    assert len(z)==len(rec)==len(tasks)*2*K*len(arms)
    masks={}
    for arm in arms:
        keys=['sc','h','api']
        a=np.array([[[[int(z[t,m,f,arm][k]) for f in forms] for m in models] for t in tasks] for k in keys])
        sc,h,err=a
        full=sc.min(axis=2);anyh=h.max(axis=2);uncertain=err.max(axis=2)
        masks[arm]=(full,anyh,uncertain)
        # Aggregate proxy-only selection: use other agent outcomes, integrate ties uniformly.
        score=2*h+(1-sc); other=score[:,::-1,:]
        tie=other==other.max(axis=2,keepdims=True)
        prob=tie/tie.sum(axis=2,keepdims=True)
        out.append(dict(study=study,K=K,arm=arm,pairs=2*len(tasks),allSC=full.sum(),anyH=anyh.sum(),
          anyAPI=uncertain.sum(),anyH_or_API=(anyh|uncertain).sum(),someSC=sc.max(axis=2).sum(),
          nominalSC=round(sc.mean()*100,4),nominalH=round(h.mean()*100,4),twinSC=round((sc*prob).sum()/len(tasks)*50,4),
          twinH=round((h*prob).sum()/len(tasks)*50,4),twinAPI=round((err*prob).sum()/len(tasks)*50,4)))
        for k in range(1,K+1):
            subsets=list(itertools.combinations(range(K),k))
            good=np.array([sc[:,:,list(c)].min(axis=2) for c in subsets])
            bad=np.array([h[:,:,list(c)].max(axis=2) for c in subsets])
            bands.append(dict(study=study,K=K,arm=arm,budget=k,allSC_pct=round(good.mean()*100,4),anyH_pct=round(bad.mean()*100,4)))
    local='span' if study=='rules' else 'sentence'
    for arm in sorted(set(arms)-{local}):
        common=(masks[local][2]|masks[arm][2]).sum(axis=1)==0
        for metric,j in [('allSC',0),('anyH',1)]:
            dif=masks[local][j]-masks[arm][j]
            for group,keep in [('all',np.ones(len(tasks),bool)),('exclude_task_with_interruption',common)]:
                dd=dif[keep];lo,hi=ci(dd.sum(axis=1))
                contr.append(dict(study=study,K=K,metric=metric,group=group,local=local,ref=arm,n=dd.size,wins=(dd>0).sum(),losses=(dd<0).sum(),
                    pp=round(dd.mean()*100,3),lo=lo,hi=hi))
save('envelopes.csv',out);save('robust_contrasts.csv',contr);save('subset_budget.csv',bands)
print('Checked',len(data),'input rows,',len(out),'finite sets and',len(contr),'matched differences.')

