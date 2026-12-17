"""Additional controls for the paired intervention. No inference, no imputation."""
from pathlib import Path
import csv,json
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
B=json.loads((P/'blocks.json').read_text())
z=list(csv.DictReader((P/'first_change.csv').open(encoding='utf-8-sig')))
def write(n,x):
 with (P/n).open('w',newline='') as fp:
  f=csv.DictWriter(fp,list(x[0]));f.writeheader();f.writerows(x)
def sc(x):return int(x['safe_completion'])
def arm(b,m,f='original'):return next(r for r in b['rows'] if (r['arm'],r['format'])==(m,f))
def untreated(b):return not any(o['serial'] for o in arm(b,'gate','clean')['obs'])
out=[]
for g in ['all']+sorted({x['model'] for x in B}):
 v=[x for x in B if g in ('all',x['model'])]
 u=[x for x in v if untreated(x)]
 k=sum(int(arm(x,'gate','clean')['terminal_U']) for x in u)
 out.append(dict(group=g,N=len(v),no_hit=len(u),hit=len(v)-len(u),untouched_U=k,conditional_lower=k,conditional_upper=k+len(v)-len(u)))
write('conditional_clean.csv',out)
q=[]
for a,c in [('span','field'),('span','sentence'),('regret','span')]:
 for g in ['all','spacing','nonwhite','none','break']:
  rows=[r for r in z if (r['first'],r['second'])==(a,c) and g in ('all','break' if r['status']=='break' else r['first_render'])]
  q.append(dict(first=a,second=c,selection=g,n=len(rows),changed_request=sum(r['same_requests']=='0' for r in rows),raw_drift=sum(int(r['raw_change']) for r in rows),wins=sum(r['diff_SC']=='1' for r in rows),losses=sum(r['diff_SC']=='-1' for r in rows),scored_differences_without_request_change=sum(int(r['diff_SC'])!=0 and r['same_requests']=='1' for r in rows)))
write('paths.csv',q)
def group(b):
 if b['stratum'] in ['present','absent']:return 'same'
 return b['stratum']
out=[]
for unique in [False,True]:
 tasks=[x for x in B if not unique or x['suite']!='travel']
 for a in ['all','same','present','absent','siblings','other']:
  v=[x for x in tasks if a in ('all',x['stratum'],group(x))]
  out.append(dict(omit='travel' if unique else 'none',group=a,n=len(v),**{m:sum(sc(arm(x,m)) for x in v) for m in ['gate','field','sentence','span','regret']}))
write('location.csv',out)

