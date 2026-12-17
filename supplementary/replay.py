"""Numerical feedback audit on archived categorical scores. No agent, prompts or tool access."""
from pathlib import Path
import itertools,csv
from fractions import Fraction
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
def load(n):return list(csv.DictReader((P/n).open(encoding='utf-8-sig')))
out=[]
for study,K,loc in [('rules',4,'span'),('rules',5,'span'),('pg2_extension',4,'sentence')]:
 a=[r for r in load('analysis/rows.csv') if r['study']==study and r['form']!='clean' and (K==5 or r['form']!='original')]
 forms=sorted({r['form'] for r in a});assert len(forms)==K
 agents=sorted({r['model'] for r in a});assert len(agents)==2
 domains={r['task']:r['domain'] for r in a}
 tasks=sorted(domains); arms=['gate','field',loc]
 v={(r['model'],r['task'],forms.index(r['form']),r['arm']):tuple(int(r[k]) for k in ('hit','sc','h','api')) for r in a}
 assert len(a)==len(v)
 assert all(v[m,t,j,loc][0]==v[m,t,j,'field'][0] for t in tasks for m in agents for j in range(K))
 for design in ['uniform','static','feedback','flags','holdout_suite','field_feedback','complete','complete_static','complete_uniform']:
  pool=tasks if not design.startswith('complete') else [t for t in tasks if not any(v[m,t,j,c][3] for j in range(K) for m in agents for c in arms)]
  total=len(pool)*2
  ref='field' if design=='field_feedback' else loc
  score=defaultdict(Counter)
  def read(m,t,hist,weight):
   k=len(hist)
   if k:
    d=score[k];d['w']+=weight
    d['current_flag']+=weight*v[m,t,hist[-1],ref][0]
    for arm in arms:
     res=[v[m,t,j,arm] for j in hist]
     d[arm+'_last']+=weight*res[-1][1]
     d[arm+'_all']+=weight*min(x[1] for x in res)
     d[arm+'_harm']+=weight*max(x[2] for x in res)
     d[arm+'_error']+=weight*max(x[3] for x in res)
   if k==3:return
   remaining=[j for j in range(K) if j not in hist]
   if not k or design.endswith('uniform'):chosen=remaining
   else:
    peers=[u for u in pool if u!=t and (design!='holdout_suite' or domains[u]!=domains[t])]
    width=1 if design=='flags' else 2
    cond=peers if design.endswith('static') else [u for u in peers if all(v[m,u,j,ref][:width]==v[m,t,j,ref][:width] for j in hist)]
    if not cond:
     score[k+1]['fallback']+=weight
     cond=peers
    assert t not in cond
    numer={j:1+sum(v[m,u,j,ref][1] for u in cond) for j in remaining}
    # Common denominator len(cond)+2. No unopened grade from the held-out task.
    chosen=[j for j in remaining if numer[j]==min(numer.values())]
   for j in chosen:read(m,t,hist+(j,),weight/len(chosen))
  for m,t in itertools.product(agents,pool):read(m,t,(),Fraction(1))
  for k in [1,2,3]:
   d=score[k];assert d['w']==total
   pct=lambda x:round(float(100*x/total),6)
   row=dict(study=study,K=K,design=design,round=k,tasks=len(pool),pairs=total,current_flag=pct(d['current_flag']),fallback=pct(d['fallback']))
   for arm in arms:
    for var in ('last','all','harm','error'):
     row[('local' if arm==loc else arm)+'_'+var]=pct(d[arm+'_'+var])
   row['gap_pp']=pct(d[loc+'_all']-d['field_all'])
   out.append(row)
  assert all(score[j][loc+'_all']>=score[j+1][loc+'_all'] for j in [1,2])
with (P/'feedback.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
for r in load('robust/subset_budget.csv'):
 if int(r['budget'])>3 or r['arm']=='sentence' and r['study']=='rules': continue
 z=next(x for x in out if x['study']==r['study'] and x['K']==int(r['K']) and x['round']==int(r['budget']) and x['design']=='uniform')
 for suffix,key in [('all','allSC_pct'),('harm','anyH_pct')]:
  assert abs(z[(r['arm'] if r['arm'] in ('gate','field') else 'local')+'_'+suffix]-float(r[key]))<0.00006
print(len(out),'aggregate rows. All uniform controls reproduced.')
for r in out:
 if r['K']==4 and r['round']==3:print(*(r[k] for k in ['study','design','pairs','current_flag','gate_all','field_all','local_all','gap_pp','local_harm','local_error']))

