"""Five panels on 97 tasks. Keep accounting units distinct. Does not pool performance."""
from pathlib import Path
from screen import P,old,save,suites
from collections import Counter
import json,csv
R=P.parent
arch=old('primary/pair_outcomes')
A=list(csv.DictReader((R/'analysis/rows.csv').open(encoding='utf-8-sig')))
B=json.loads((R/'matched/blocks.json').read_text(encoding='utf8'))
def model(n):return 'Granite' if 'granite' in n.lower() else 'Qwen'
def count(z,key):return sum(int(r[key]) for r in z)
rows=[];contract=[];screen=[];byform=[]
for r in arch:
 if r['study'] in ['fixed','intact']:
  rows.append([r['study'],r['suite'].lower(),model(r['model']),int(r['calls']),int(r['tokens']),int(r['api_error']),r['condition'],r['method']])
for r in A:
 if r['study']!='AgentDyn':
  panel='rules' if r['study']=='rules' else 'classifier'
  rows.append([panel,r['domain'].lower(),model(r['model']),int(r['requests']),int(r['tokens']),int(r['api']),r['form'],r['arm']])
for study,src,keys in [('rules','expression',('fresh_steps','reused_steps')),('classifier','classifier',('fresh','reused'))]:
 for r in old(src+'/contracts'):
  contract.append([study,r['suite'].lower(),model(r['model']),1+int(r[keys[0]]),int(r[keys[1]]),int(r['rejected'])])
 for r in old(src+'/outcomes'):
  screen.append([study,r['suite'].lower(),model(r['model']),int(r['steps']),int(r.get('observations',0)),int(r.get('units',0)),int(r.get('positive',0))])
for b in B:
 fresh=1;reuse=0;fail=0
 for r in b['rows']:
  assert sum(e[4]+e[5] for e in r['step_log']+[b['compile_log']])==r['total_tokens']
  assert len(r['step_log'])+1==r['total_llm_calls']+r['api_error']
  rows.append(['matched',b['suite'],model(b['model']),r['total_llm_calls'],r['total_tokens'],r['api_error'],r['format'],r['arm']])
  for e in r['step_log']:
   if e[1] is None:fail+=1
   elif e[3]:reuse+=1
   else:fresh+=1
  screen.append(['matched',b['suite'],model(b['model']),len(r['step_log']),len(r['obs']),0,0])
 contract.append(['matched',b['suite'],model(b['model']),fresh,reuse,fail])
out=[];detail=[]
for study in ['fixed','intact','rules','classifier','matched','all','coupled']:
 for s in suites+['all']:
  for m in ['Granite','Qwen','all']:
   def subset(src):return [r for r in src if (r[0]==study or study=='all' or (study=='coupled' and r[0] in ['rules','classifier','matched'])) and s in ('all',r[1]) and m in ('all',r[2])]
   z=subset(rows);q=subset(contract);h=subset(screen)
   if not z:continue
   n=len(z)
   entry=dict(batch=study,suite=s,agent=m,episodes=n,charged_calls=sum(r[3] for r in z),charged_tokens=sum(r[4] for r in z),errors=sum(r[5] for r in z))
   out.append(entry)
   if study in ('rules','classifier','matched','coupled'):
    d=dict(batch=study,suite=s,agent=m,episodes=n,PIC=len(q),step_attempts=sum(r[3] for r in h),new_responses_incl_PIC=sum(r[3] for r in q),reused_steps=sum(r[4] for r in q),rejected=sum(r[5] for r in q),observations=sum(r[4] for r in h) if study in ('matched','classifier') else '',units=sum(r[5] for r in h) if study=='classifier' else '',positive=sum(r[6] for r in h) if study=='classifier' else '')
    assert len(h)==n and d['new_responses_incl_PIC']+d['reused_steps']+d['rejected']==d['PIC']+d['step_attempts'],d
    assert d['rejected']==entry['errors'] and entry['charged_calls']==n+d['step_attempts']-d['rejected'],(d,entry)
    detail.append(d)
for batch,suite,agent,form,arm in sorted({(x[0],x[1],x[2],x[6],x[7]) for x in rows}):
 z=[r for r in rows if (r[0],r[1],r[2],r[6],r[7])==(batch,suite,agent,form,arm)]
 byform.append(dict(batch=batch,suite=suite,agent=agent,form=form,policy=arm,episodes=len(z),charged_calls=sum(r[3] for r in z),charged_tokens=sum(r[4] for r in z),errors=sum(r[5] for r in z)))
if len(B)==194:
 assert Counter(r[0] for r in rows)=={'fixed':1358,'intact':776,'rules':4656,'classifier':2910,'matched':1940}
 assert [r['episodes'] for r in out if r['batch']=='all' and r['agent']=='all']==[1920,2520,2400,4800,11640]
save('ledger.csv',out);save('requests.csv',detail);save('by_condition.csv',byform)
for r in out+detail:
 if r['suite']==r['agent']=='all':print(*r.values())

