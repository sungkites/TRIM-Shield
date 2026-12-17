"""Finite-population leave-one-instruction-out regret audit. No raw benchmark content."""
from pathlib import Path
from fractions import Fraction as F
import csv,math
P=Path(__file__).resolve().parent
z=list(csv.DictReader((P.parent/'projection_audit/tables/external.csv' if (P.parent/'projection_audit').exists() else P.parent/'trial/projection_audit/tables/external.csv').open(encoding='utf-8-sig')))
groups={}
for r in z:
    assert int(r['sameD_S'])==1 and int(r['span_size'])>0
    groups.setdefault(int(r['inst']),[]).append(tuple(int(r[k]) for k in ['span_size','field_size','span_outside','span_miss','field_outside']))
assert len(groups)==62 and all(len(x)==17 for x in groups.values())
scores={t:max(F(row[3],row[0]) for row in g) for t,g in groups.items()}
res=[]
for pct in (5,10,15,20):
    rank=math.ceil(F((100-pct)*len(groups),100))
    for w in (1,2,4,8,10,12,16):
        stats=dict(alpha=pct/100,rank=rank,w=w,groups=0,within=0,regret_valid=0,n=0,span=0,field=0,loss=0,fixed_cv=0,oracle=0,total_regret=0,sum_bound=0,excess=0,groups_excess=0,soft_upper=0)
        qs=[]
        for j,records in groups.items():
            q=sorted(x for k,x in scores.items() if k!=j)[rank-1]
            qs.append(float(q));stats['groups']+=1
            stats['within']+=scores[j]<=q
            # Best constant action on all OTHER instructions. No cross-group label access at test time.
            other=sum(o+w*m-u for i,g in groups.items() if i!=j for d,f,o,m,u in g)
            bad=0
            for d,f,o,m,u in records:
                k=math.floor(q*d);x=f-d
                a=max(0,(1+w)*min(k,x)-x)
                b=x
                select=int(b<a)
                stats['span' if select==0 else 'field']+=1
                L=[o+w*m,u];r=L[select]-min(L)
                stats['n']+=1; stats['loss']+=L[select];stats['oracle']+=min(L)
                stats['fixed_cv']+=L[int(other>0)]
                stats['total_regret']+=r;stats['sum_bound']+=min(a,b)
                stats['excess']+=r>min(a,b)
                bad+=int(r>min(a,b))
                e=max(0,m-k)
                assert r<=min(a,b)+(1+w)*e
                stats['soft_upper']+=min(a,b)+(1+w)*e
            stats['groups_excess']+=int(bad>0)
            stats['regret_valid']+=int(bad==0)
        stats['qmin']=round(min(qs),5);stats['qmax']=round(max(qs),5)
        assert stats['within']>=rank and stats['regret_valid']>=stats['within']
        res.append(stats)
with (P/'calibration.csv').open('w',encoding='utf8',newline='') as fh:
    w=csv.DictWriter(fh,list(res[0]));w.writeheader();w.writerows(res)
print('Checked',len(res),'settings across 62 held-out instruction groups.')

