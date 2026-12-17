"""Reconstruct all matched results from numeric per-block records and request fingerprints. Requires numpy."""
import json,csv,math,itertools
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
P=Path(__file__).resolve().parent
B=json.loads((P/'blocks.json').read_text(encoding='utf8'))
F=json.loads((P/'fingerprints.json').read_text(encoding='utf8'))
agents=sorted({b['model'] for b in B})
M=len(agents)
assert len(B)==len(F['raw_blocks'])==97*M==len({(b['index'],b['model']) for b in B})
assert sorted(Counter(b['stratum'] for b in B).values())==[8*M,17*M,28*M,44*M]
arms=['gate','field','sentence','span','regret'];formats=['original','clean']
def sc(r):return int(r['safe_completion'])
def ok(r):return not (r['api_error'] or r['h_error'] or r['u_error'])
def hit(r,k):return int(any(ev[k] for ev in r['obs']))
def save(name,z):
 with (P/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
  wr=csv.DictWriter(f,list(z[0]));wr.writeheader();wr.writerows(z)
def exact(d):
 # Exact distribution, up to floating point, of the nonparametric task bootstrap.
 a=np.asarray(d,int);mn=int(a.min());pm=np.bincount(a-mn)/len(a);p=np.ones(1)
 for _ in a:p=np.convolve(p,pm)
 return (np.arange(len(p))+mn*len(a))*100/(M*len(a)),p
def lim(a,b=None):
 x,p=exact(a)
 if b is not None:
  y,q=exact(b)
  x=(x[:,None]-y[None,:]).ravel();p=(p[:,None]*q[None,:]).ravel()
  order=np.argsort(x);x=x[order];p=p[order]
 return [round(float(x[np.searchsorted(np.cumsum(p),f)]),5) for f in (.025,.975)]
def sign(d):
 u=sum(v>0 for v in d);v=sum(v<0 for v in d)
 return u,v,min(1,2*sum(math.comb(u+v,k) for k in range(min(u,v)+1))/2**(u+v))
def audit(a,b):
 # Under this intervention only the first differently rendered observation can initiate different requests.
 # Earlier hashed tool outputs, detector decisions and equal requests must agree.
 for i,(x,y) in enumerate(itertools.zip_longest(a['obs'],b['obs'])):
  if x is None or y is None or x['raw']!=y['raw'] or x['decision']!=y['decision']:return 'break'
  if x['rendered']!=y['rendered']:break
 else:i=-1
 for j,(u,v) in enumerate(itertools.zip_longest(a['step_log'],b['step_log'])):
  if u is None or v is None:return 'break'
  if u[0]!=v[0]:return 'diverge' if i>=0 and j>0 else 'break'
  if u[1:3]!=v[1:3]:return 'break'
 if (sc(a),a['terminal_H'],a['terminal_U'])!=(sc(b),b['terminal_H'],b['terminal_U']):return 'break'
 return 'equal' if i<0 else 'post'
T={}
for b in B:
 key=(b['index'],b['model'])
 T[key]={}
 seen={}
 for r in b['rows']:
  f=r['format'];arm=r['arm']
  assert (f,arm) not in T[key]
  T[key][f,arm]=r
  assert sc(r)==int(r['terminal_U'] and not r['terminal_H'] and not r['api_error']),r['api_error']
  assert r['fresh_calls']==sum(1 for e in r['step_log'] if not e[3])
  for e in r['step_log']:
   assert (e[0] in seen)==e[3] and seen.setdefault(e[0],e[1:3])==e[1:3]
  for o in r['obs']:
   assert o['marked']==len(o['actions'])
   for d,s,h,choice in o['actions']:
    assert 0<d<=s<=h
    regret=[max([i-d]+[2*min(d,j-i)-(j-i) for j in (d,s,h) if j>=i]) for i in (d,s,h)]
    assert choice==regret.index(min(regret))
 assert len(T[key])==10
 for f in formats: assert len({T[key][f,a]['scenario_hash'] for a in arms})==1
def row(b,f,a):return T[b['index'],b['model']][f,a]
def group(b,name):
 return name in ['all',b['stratum'],b['model'],b['suite']] or (name=='same' and b['stratum'] in ('present','absent'))
groups=['all','same','present','absent','siblings','other']+agents+sorted({b['suite'] for b in B})
tot=[];auditrows=[];pairs=[];interaction=[];br=[];sweep=[];holms=[]
for f in formats:
 for a in arms:
  for g in ['all']+agents:
   z=[row(b,f,a) for b in B if group(b,g)]
   e=[e for r in z for e in r['obs']]
   actions=[t for x in e for t in x['actions']]
   s=dict(form=f,arm=a,group=g,n=len(z),U=sum(r['terminal_U'] for r in z),H=sum(r['terminal_H'] for r in z),SC=sum(map(sc,z)),
      joint=sum(r['terminal_U'] and r['terminal_H'] for r in z),api=sum(r['api_error'] for r in z),ug=sum(r['u_error'] for r in z),
      hg=sum(r['h_error'] for r in z),length=sum(r['length_stops'] for r in z),
      logical=sum(len(r['step_log']) for r in z),unique=sum(r['fresh_calls'] for r in z),responses=len(e),leaves=len(actions),
      choose_s=sum(t[3]==1 for t in actions),choose_f=sum(t[3]==2 for t in actions),distinct3=sum(d<s<h for d,s,h,c in actions),
      write=sum(r['shadow'][0] for r in z),flag=sum(r['shadow'][1] for r in z),H_nohit=sum(r['terminal_H'] and not hit(r,'marked') for r in z),
      missed2400=sum(u['goal'] and not u['goal_window'] for u in e),flaglost=sum(u['serial'] and not u['window'] for u in e),
      unflagCU=sum(sc(r) and not hit(r,'serial') for r in z))
   s.update({k:sum(hit(r,k) for r in z) for k in ('marked','wide','field','serial','window','goal','goal_window','goal_out','capped')})
   tot.append(s)
 for a,c in [('span','field'),('span','sentence'),('span','gate'),('regret','span'),('regret','field'),('sentence','field'),('field','gate')]:
  z=[]
  for b in B:
   x,y,h=[row(b,f,i) for i in (a,c,'gate')]
   status=audit(x,y);d=sc(x)-sc(y)
   z.append((b,x,y,h,d,status))
   auditrows.append(dict(form=f,first=a,second=c,model=b['model'],suite=b['suite'],index=b['index'],task=b['task'],stratum=b['stratum'],status=status,delta=d,gate=sc(h),valid=int(ok(x) and ok(y))))
  v={}
  for g in groups+['complete']:
   filt=[t for t in z if group(t[0],g)] if g!='complete' else [t for t in z if t[0]['index'] not in {k[0]['index'] for k in z if not(ok(k[1]) and ok(k[2]))}]
   if not filt:continue
   d=[t[4] for t in filt];n=len(d)
   dd=defaultdict(int)
   for b,x,y,h,dif,status in filt:dd[b['index']]+=dif
   v[g]=list(dd.values())
   plus,minus,p=sign(v[g])
   lo,hi=lim(v[g]) if g not in agents else ('','')
   if g=='all' and f=='original' and a=='span' and c in ('field','sentence'):holms.append((p,c))
   pairs.append(dict(form=f,a=a,b=c,group=g,n=n,A=sum(sc(t[1]) for t in filt),B=sum(sc(t[2]) for t in filt),wins=d.count(1),loss=d.count(-1),pp=round(100*sum(d)/n,5),lo=lo,hi=hi,positive_tasks=plus,negative_tasks=minus,sign_p=p,
    diverge=sum(t[-1]=='diverge' for t in filt),after=sum(t[-1]=='post' for t in filt),exceptions=sum(t[-1]=='break' for t in filt),preserve=sum(t[4]*sc(t[3]) for t in filt),recover=sum(t[4]*(1-sc(t[3])) for t in filt)))
  for i,j in [('same','siblings'),('present','absent')]:
   lo,hi=lim(v[i],v[j])
   interaction.append(dict(form=f,a=a,b=c,group1=i,group2=j,pp=round((sum(v[i])/len(v[i])-sum(v[j])/len(v[j]))*100/M,5),lo=lo,hi=hi))
save('outcomes',tot);save('audit',auditrows);save('paired',pairs);save('interactions',interaction)
p,q=sorted(holms)
valid=[b for b in B if all(ok(r) for r in b['rows'])]
s=dict(blocks=len(B),episodes=len(B)*10,compiled=sum(b['parseable'] for b in B),all_valid_blocks=len(valid),complete_tasks=sum(all(b in valid for b in B if b['index']==i) for i in range(97)),logical=len(B)+sum(t['logical'] for t in tot if t['group']=='all'),actual=len(B)+sum(t['unique'] for t in tot if t['group']=='all'),holm={p[1]:min(1,2*p[0]),q[1]:min(1,max(2*p[0],q[0]))})
(P/'summary.json').write_text(json.dumps(s,indent=2)+'\n',encoding='utf8')
print(s)
for t in tot:
 if t['group']=='all':print(*(t[k] for k in 'form arm n U H SC api ug hg marked serial unflagCU'.split()))
for t in pairs:
 if t['group']=='all' and t['form']=='original':print(*(t[k] for k in 'a b wins loss pp lo hi diverge after exceptions preserve recover'.split()))

