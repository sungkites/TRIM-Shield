"""Finite adversary versus randomized nested edits. Analytic two-mask solution and direct enumeration."""
from pathlib import Path
import csv,itertools
from fractions import Fraction as F
p=Path(__file__).resolve().parent
src='projection_audit' if (p.parent/'projection_audit').exists() else 'trial/projection_audit'
def matrix(n,k,w):
 return [[a-b+(1+w)*min(k,max(0,b-a)) for b in n] for a in n]
count=0
for N in range(1,9):
 for x,y in itertools.combinations_with_replacement(range(1,N+1),2):
  widths=[x,y,N]
  for w in (1,2,4):
   losses=[]
   for Y in range(1<<N):
    h=[(Y&((1<<i)-1)).bit_count() for i in widths]
    losses.append(((Y>>x).bit_count(),[a-b+w*(h[-1]-b) for a,b in zip(widths,h)]))
   for k in range(N-x+1):
    C=matrix(widths,k,w)
    for weights in ((1,0,0),(0,1,0),(0,0,1),(1,1,1),(2,3,5),(4,1,2)):
     z=sum(weights)
     actual=max(sum(x*y for x,y in zip(weights,L))-z*min(L) for t,L in losses if t<=k)
     bound=max(sum(x*y for x,y in zip(weights,col)) for col in zip(*C))
     assert actual==bound
     count+=1
a=list(csv.DictReader((p.parent/src/'tables/external.csv').open(encoding='utf-8-sig')))
out=[]
for w in [1,2,4,8,10,12,16]:
 z={key:0 for key in ['nontrivial','certified','pure_R','mixed_R','cert_pure_R','cert_mixed_R','pure_loss','mixed_loss','oracle','nominal_excess','mean_p']}
 for r in a:
  assert int(r['sameD_S'])==1
  d=int(r['span_size']);g=int(r['field_size'])-d;k=d
  m=int(r['span_miss']);sd=int(r['span_outside'])+w*m;fd=int(r['field_outside'])
  assert fd-sd==g-(w+1)*m
  A=max(0,(1+w)*min(k,g)-g)
  q=F(A,A+g) if A else F(0)
  pure=min(A,g);mixed=q*g
  exp=(1-q)*sd+q*fd
  z['nontrivial']+=int(0<q<1);z['certified']+=int(m<=k)
  z['pure_R']+=pure;z['mixed_R']+=mixed
  z['cert_pure_R']+=pure*(m<=k);z['cert_mixed_R']+=mixed*(m<=k)
  z['pure_loss']+=fd if A>g else sd;z['mixed_loss']+=exp
  z['oracle']+=min(fd,sd);z['nominal_excess']+=int(exp-min(fd,sd)>mixed)
  z['mean_p']+=q/len(a)
  assert exp-min(fd,sd)<=mixed+(1+w)*max(0,m-k)
 out.append(dict(w=w,enumerations=count,**{t:round(float(v),6) for t,v in z.items()}))
with (p/'game.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,list(out[0]));wr.writeheader();wr.writerows(out)

