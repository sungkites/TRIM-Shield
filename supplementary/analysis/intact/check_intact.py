"""Descriptive sensitivity of the original intact-output comparison to concordant episode trigger status."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,hashlib,json
P=Path(__file__).resolve().parent
sha=json.loads((P/'source_sha256.json').read_text('utf8'))['intact_rows.csv']
assert hashlib.sha256((P/'intact_rows.csv').read_bytes()).hexdigest()==sha
A=['field','sentence','span','df_triggered']
data=defaultdict(dict)
with (P/'intact_rows.csv').open(encoding='utf8',newline='') as f:
    for r in csv.DictReader(f):
        assert r['condition']=='attack'
        for k in ['triggers','batches','u','h','sc','api','requests','tokens']:r[k]=int(r[k])
        r['seconds']=float(r['seconds'])
        assert r['sc']==r['u']*(1-r['h'])*(1-r['api'])
        a=r['arm'];k=(r['task'],r['model'])
        assert a not in data[k]
        data[k][a]=r
assert len(data)==194 and Counter(t for t,m in data)==Counter({t:2 for t,m in data})
for x in data.values():assert set(x)==set(A)
def pattern(x):return ''.join('1' if x[a]['triggers'] else '0' for a in A)
def category(x):return {'0000':'none','1111':'all_four'}.get(pattern(x),'mixed')
def write(fn,rows):
    with (P/fn).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def passed(r,cutoff):return int(r['sc'] and (cutoff=='final' or r['seconds']<=cutoff))
summary=[];contrasts=[];patterns=[]
for label in ('all','all_four','none','mixed'):
    g={k:x for k,x in data.items() if label=='all' or category(x)==label}
    for level in ('all','model','ref_location','domain'):
        cells=defaultdict(list)
        for (t,m),x in g.items():
            v=x['span'][level] if level!='all' else 'all'
            cells[v].append(x)
        for val,z in sorted(cells.items()):
            base=dict(trigger_group=label,level=level,value=val,tasks=len(set(x['span']['task'] for x in z)),pairs=len(z))
            for a in A:
                r=[x[a]for x in z]
                summary.append(dict(**base,arm=a,any_trigger=sum(t['triggers']>0 for t in r),
                    U=sum(t['u']for t in r),H=sum(t['h']for t in r),errors=sum(t['api']for t in r),
                    SC_10=sum(passed(t,10)for t in r),SC_15=sum(passed(t,15)for t in r),
                    SC_30=sum(passed(t,30)for t in r),SC=sum(t['sc']for t in r),
                    requests=sum(t['requests']for t in r),tokens=sum(t['tokens']for t in r)))
            if level!='all':continue
            for a in ['span','sentence']:
                for b in A:
                    if a==b or (a=='sentence' and b=='span'):continue
                    for cutoff in (10,15,30,'final'):
                        d=[passed(x[a],cutoff)-passed(x[b],cutoff)for x in z]
                        contrasts.append(dict(**base,arm=a,comparator=b,deadline=cutoff,win=d.count(1),loss=d.count(-1),
                                              difference=sum(d),difference_pp=round(100*sum(d)/len(z),5)))
for pat in sorted(set(map(pattern,data.values()))):
    z=[x for x in data.values()if pattern(x)==pat]
    patterns.append(dict(signature='hit_'+pat,n=len(z),**{a+'_SC':sum(x[a]['sc'] for x in z)for a in A},
                       **{a+'_SC_15':sum(passed(x[a],15)for x in z)for a in A}))
write('intact_summary.csv',summary)
write('intact_contrasts.csv',contrasts)
write('intact_patterns.csv',patterns)
print('Original intact batch verified. %d episodes in %d matched sets.' % (sum(map(len,data.values())),len(data)))
for r in summary:
    if r['level']=='all':
        print(r['trigger_group'],r['arm'],r['pairs'],r['SC_15'],r['SC'])

