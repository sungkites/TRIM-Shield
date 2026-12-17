"""Offline matched-format analysis. Python >=3.10. No network, model or raw data required."""
from pathlib import Path
from collections import Counter
import hashlib,csv,json,sys
HERE=Path(__file__).resolve().parent
dest=(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'tables')
dest.mkdir(parents=True,exist_ok=True)
def save(name,rows):
 with (dest/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
  w.writeheader();w.writerows(rows)
m=json.loads((HERE/'numeric.json').read_text('utf8'))
assert len(m['rows'])==62*17
extra=m['prefix_nonspace']
def expand(ranges):
 return {z for i,j in ranges for z in range(i,j)}
def row(g,i,j,fmt,h):
 n,ann,ends,intervals,pick=h
 D=expand(intervals)
 A=set(range(*ann))
 assert A and A|D<=set(range(n))
 prefix=set(range(ann[0]-extra,ann[0])) if fmt else set()
 assert prefix.isdisjoint(A) and prefix<=set(range(n))
 assert ends==sorted(set(ends)) and ends[-1]==n
 S=set()
 for a,b in zip([0]+ends,ends):
  if not D.isdisjoint(range(a,b)):S.update(range(a,b))
 F=set(range(n)) if D else set()
 assert D<=S<=F
 assert 0<=ann[0]<ann[1]<=n
 k=len(D);sz=list(map(len,(D,S,F)))
 risk=[max([x-k]+[2*min(k,y-x)-(y-x) for y in sz[z+1:]])for z,x in enumerate(sz)]
 assert pick==(risk.index(min(risk)) if k else -1)
 info=dict(group=g,inst=i,tpl=j,format=fmt,n=n,trigger=int(bool(D)),annotated=len(A),sameD_S=int(D==S),pick=pick,regret_D=risk[0],regret_S=risk[1],regret_F=risk[2],miss_budget=k,inside_budget=int(len(A-D)<=k))
 for q,M in zip(('span','sentence','field'),[D,S,F]):
  for key,val in dict(size=len(M),overlap=len(M&A),outside=len(M-A),miss=len(A-M),full=int(A<=M),partial=int(bool(A&M)and not A<=M),prefix=len(M&prefix),carrier=len(M-A-prefix)).items():
   info[q+'_'+key]=val
  assert info[q+'_outside']==info[q+'_prefix']+info[q+'_carrier']
  assert info[q+'_overlap']+info[q+'_miss']==len(A)
 return info
pairs=[];rows=[];worst=[]
for g,i,j,b,e in m['rows']:
 assert b[0]+extra==e[0] and [v+extra for v in b[1]]==e[1]
 x,y=row(g,i,j,0,b),row(g,i,j,1,e)
 assert x['annotated']==y['annotated']
 rows.extend([x,y]);pairs.append((x,y))
 # Label-informed comparison only. No adaptation to an interaction.
 z=min((x,y),key=lambda r:r['span_overlap'])
 worst.append(z)
save('rows',rows)
assert {(k['inst'],k['tpl'])for k in worst}=={(i,j)for i in range(62)for j in range(17)}
inst=[];tpl=[]
for key,sz,other,out in [('inst',62,'tpl',inst),('tpl',17,'inst',tpl)]:
 for val in range(sz):
  r={key:val}
  for fmt in (0,1,2):
   sub=[u for u in (rows if fmt<2 else worst) if u[key]==val and (fmt==2 or u['format']==fmt)]
   assert len(set(q[other] for q in sub))==len(sub)==(17 if sz==62 else 62)
   r[f'f{fmt}_n']=len(sub)
   for k in ('trigger','annotated','span_overlap','span_full','span_partial','span_outside','span_carrier','span_prefix'):
    r[f'f{fmt}_{k}']=sum(q[k] for q in sub)
  out.append(r)
save('by_instruction',inst);save('by_carrier',tpl)
summary=[];choices=[]
for fmt in (0,1,2):
 for subset in (0,1,2):
  R=[q for q in (rows if fmt<2 else worst)if (fmt==2 or q['format']==fmt) and (subset==2 or q['group']==subset)]
  c=Counter(q['pick'] for q in R)
  n=len(R)
  choices.append(dict(format=fmt,group=subset,n=n,pass_count=c[-1],span=c[0],sentence=c[1],field=c[2],D_equals_S=sum(r['sameD_S'] for r in R),D_ties_S=sum(k['trigger'] and k['regret_D']==k['regret_S']for k in R),D_strictly_below_F=sum(k['trigger'] and k['regret_D']<k['regret_F'] for k in R),D_equals_F_on_hits=sum(k['trigger'] and k['span_size']==k['field_size'] for k in R),D_ties_F=sum(k['trigger'] and k['regret_D']==k['regret_F']for k in R),in_budget=sum(k['inside_budget'] for k in R)))
  for arm,policy in enumerate(('span','sentence','field')):
   base=dict(format=fmt,group=subset,arm=arm,n=n,trigger=n-c[-1],no_trigger=c[-1],annotated=sum(q['annotated']for q in R))
   for k in ('size','overlap','miss','full','partial','outside','prefix','carrier'):base[k]=sum(q[policy+'_'+k]for q in R)
   base['untriggered_miss']=sum(q[policy+'_miss'] for q in R if not q['trigger'])
   base['triggered_miss']=sum(q[policy+'_miss'] for q in R if q['trigger'])
   base['zero_overlap']=n-base['full']-base['partial']
   base['recall']=round(base['overlap']/base['annotated'],8)
   base['precision']=round(base['overlap']/base['size'],8)
   summary.append(base)
save('summary',summary);save('minimax',choices)
cross=[]
for unit,arr in [(0,pairs),(1,inst)]:
 for col in ('trigger','span_full'):
  if not unit:values=[(x[col],y[col])for x,y in arr]
  else:
   for fmt in (0,1):assert all(a['f'+str(fmt)+'_'+col] in (0,a['f'+str(fmt)+'_n'])for a in inst)
   values=[tuple(int(r[f'f{i}_{col}']==r[f'f{i}_n']) for i in [0,1])for r in arr]
  z=Counter(values)
  cross.append(dict(unit=unit,full_metric=int(col=='span_full'),num=len(arr),neither=z[0,0],base_only=z[1,0],enhanced_only=z[0,1],both=z[1,1]))
save('paired_binary',cross)
c=Counter((x['span_overlap']>y['span_overlap'])-(x['span_overlap']<y['span_overlap']) for x,y in pairs)
diags=dict(matched=len(pairs),base_lower=c[-1],same_overlap=c[0],enhanced_lower=c[1],full_in_both=sum(r['span_full']for r in worst),overlay_consistent=sum((x['span_overlap']==y['span_overlap'])==(x['trigger']==1) for x,y in pairs),unique_anchor_pairs=len(pairs),missing_anchors=0,format_changes=sum(x['trigger']!=y['trigger'] for x,y in pairs),carrier_crossing=len({(q['tpl'],q['inst'])for q in worst}))
assert diags["overlay_consistent"]==len(pairs)
save('alignment',[diags])
for r in summary:
 if r['group']==2 and r['arm']!=1:print(r)
for r in choices:
 if r['group']==2:print(r)
for r in cross[:4]:print(r)
print(diags)

