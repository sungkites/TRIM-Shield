"""Pairwise check of the first changed input on the archived matched block."""
import json,csv,collections,itertools
from pathlib import Path
from fractions import Fraction
P=Path(__file__).resolve().parent
blocks=json.loads((P/'matched/blocks.json').read_text())
assert len(blocks)==194
def arm(u,a):return next(x for x in u['rows'] if x['arm']==a and x['format']=='original')
def first(x,y,f):
 return next((i for i,(p,q) in enumerate(itertools.zip_longest(x,y)) if p is None or q is None or f(p)!=f(q)),None)
def per_pair(u,m,n):
 a,b=arm(u,m),arm(u,n)
 assert a['scenario_hash']==b['scenario_hash']
 x,y=a['obs'],b['obs']
 z,t=a['step_log'],b['step_log']
 i=first(x,y,lambda o:o['rendered'])
 j=first(z,t,lambda o:o[0])
 r=first(x,y,lambda o:o['raw'])
 assert all(p[:3]==q[:3] for p,q in zip(z[:j],t[:j]))
 v=int(a['safe_completion'])-int(b['safe_completion'])
 d=dict(task=u['index'],model=u['model'],A=m,B=n,has_output=int(bool(x and y)),shared_first=int(bool(x and y) and r!=0),display=int(i!=None),request=int(j!=None),outcome=v,cap=0,interruption=int(a['api_error'] or b['api_error']))
 if i is None:
  assert j is None and v==0
  tag='unchanged'
 elif r is not None and r<=i:tag='raw_drift'
 else:
  assert i<min(len(x),len(y))
  assert all(p['decision']==q['decision'] for p,q in zip(x[:i+1],y[:i+1]))
  # Directly test the one-observation/one-request prefix relation in these records.
  assert j==i+1 and j<min(len(z),len(t))
  d['cap']=int(x[i]['capped'] or y[i]['capped'])
  larger={'field':2,'sentence':1}.get(n)
  wider=any(k[0]<k[larger if larger else k[3]] for k in x[i]['actions'])
  tag='extra_nonspace' if wider else 'equal_counts'
 return dict(**d,group=tag)
def save(n,records):
 with (P/n).open('w',newline='') as f:
  w=csv.DictWriter(f,list(records[0])); w.writeheader();w.writerows(records)
out=[];detail=[]
for m,n in [('span','field'),('span','sentence'),('regret','span')]:
 a=[per_pair(u,m,n) for u in blocks];detail+=a
 bad={x['task'] for x in a if x['interruption']}
 for filt in ['all','complete']:
  panel=[x for x in a if filt=='all' or x['task'] not in bad]
  assert len(panel)%2==0
  for h in ['all','extra_nonspace','equal_counts','unchanged','raw_drift']:
   sub=[x for x in panel if h=='all' or x['group']==h]
   if not sub:continue
   w=sum(x['outcome']==1 for x in sub);l=sum(x['outcome']==-1 for x in sub)
   numbers={key:sum(x[key] for x in sub) for key in ('has_output','shared_first','display','request','cap','interruption')}
   k=sum(x['request'] for x in sub if x['group'] in ('extra_nonspace','equal_counts'))
   b=sum(x['outcome'] for x in sub if x['group'] in ('extra_nonspace','equal_counts'))
   residual=w-l-b
   assert not residual
   if k:assert Fraction(k,len(panel))*Fraction(b,k)==Fraction(w-l,len(panel))
   row=dict(first=m,second=n,sample=filt,subset=h,den=len(panel),pairs=len(sub),**numbers,edit_B=k,wins=w,losses=l,discordances=w+l,
     B_pct=round(100*k/len(panel),6),conditional_pp=round(100*b/k,6) if k else '',contribution_pp=round(100*(w-l)/len(panel),6))
   out.append(row)
   if filt=='all':print(m,n,h,*(row[q] for q in ['pairs','shared_first','display','request','cap','edit_B','wins','losses','conditional_pp','contribution_pp']))
save('paths_r2.csv',out);save('pairs_r2.csv',detail)

