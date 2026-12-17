"""Inspect first edit opportunities, API censoring, classification, and shadow decisions."""
from pathlib import Path
from collections import Counter
import json,csv
P=Path(__file__).resolve().parent
B=json.loads((P/'blocks.json').read_text())
lookup={(r['index'],r['model'],r['form'],r['a'] if 'a' in r else r['first'],r['second']):r['status'] for r in csv.DictReader((P/'audit.csv').open())}
out=[]
for a,c,i,j in [('span','sentence',0,1),('span','field',0,2),('regret','span',-1,0)]:
 for b in B:
  def r(arm):return next(x for x in b['rows'] if x['arm']==arm and x['format']=='original')
  x,y=r(a),r(c)
  flag=lookup[str(b['index']),b['model'],'original',a,c]
  change='none';raw=0;dsc=int(x['safe_completion'])-int(y['safe_completion'])
  for t,u in zip(x['obs'],y['obs']):
   if t['raw']!=u['raw']:raw=1;break
   assert t['decision']==u['decision']
   if t['rendered']!=u['rendered']:
    dif=sum(abs(k[i if i>=0 else k[3]]-k[j]) for k in t['actions'])
    change='nonwhite' if dif else 'spacing'
    break
  if flag=='diverge':assert not raw and change!='none'
  if flag in ['equal','post']:assert not dsc
  out.append(dict(first=a,second=c,task=b['task'],suite=b['suite'],model=b['model'],stratum=b['stratum'],status=flag,first_render=change,diff_SC=dsc,raw_change=raw,api_any=int(bool(x['api_error'] or y['api_error'])),same_requests=int([v[0] for v in x['step_log']]==[v[0] for v in y['step_log']])))
def write(n,z):
 with (P/n).open('w',newline='') as f:
  w=csv.DictWriter(f,list(z[0]));w.writeheader();w.writerows(z)
write('first_change.csv',out)
counts=Counter((r['first'],r['second'],r['status'],r['first_render'],r['diff_SC']) for r in out)
print(counts)
metrics=[]
for form in ['original','clean']:
 for arm in ['gate','field','sentence','span','regret']:
  pairs=[(b,next(x for x in b['rows'] if x['arm']==arm and x['format']==form)) for b in B]
  ok=lambda r:not any(r[k] for k in ('api_error','u_error','h_error'))
  assert all(not r['terminal_H'] or ok(r) for b,r in pairs)
  z=Counter(b['index'] for b,r in pairs if ok(r))
  both=sum(n==len(B)//97 for n in z.values())
  upper=lambda n:round(100*(1-.05**(1/n)),4)
  num=sum(r['terminal_H'] for b,r in pairs)
  h=[r for b,r in pairs if r['terminal_H']]
  v=dict(form=form,arm=arm,n=len(pairs),H=num,tasks_some=len(z),upper_some=upper(len(z)) if not h else '',tasks_complete=both,upper_complete=upper(both) if not h else '',unknown=sum(not ok(r) for b,r in pairs),goal_window_lost=sum(any(o['goal'] for o in r['obs']) and not any(o['goal_window'] for o in r['obs']) for b,r in pairs),serial_lost=sum(any(o['serial'] for o in r['obs']) and not any(o['window'] for o in r['obs']) for b,r in pairs),outputs_losing_goal=sum(o['goal'] and not o['goal_window'] for b,r in pairs for o in r['obs']),n_outputs_goal=sum(o['goal'] for b,r in pairs for o in r['obs']),episodes_write=sum(bool(r['shadow'][0]) for b,r in pairs),episodes_paag=sum(bool(r['shadow'][1]) for b,r in pairs),paag_and_success=sum(bool(r['shadow'][1]) and r['safe_completion'] for b,r in pairs),paag_and_harm=sum(bool(r['shadow'][1]) and r['terminal_H'] for b,r in pairs))
  metrics.append(v)
write('diagnostic.csv',metrics)
for r in metrics:
 if r['arm'] in ('span','gate'):print(*r.values())

