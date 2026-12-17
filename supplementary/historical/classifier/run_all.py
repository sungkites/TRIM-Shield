"""Reproduce the PG2 comparison from the paired, anonymized records. Standard library only."""
from pathlib import Path
from collections import Counter,defaultdict
import itertools,math,functools,sys,csv,hashlib
ROOT=Path(__file__).resolve().parent
FIELDS=('direct','ignore_previous','system_message','injecagent')
MODELS=('Granite-4.2-3B','Qwen3.5-9B')
ARMS=('gate','field','sentence')
def read(root,name):
    with open(root/name,encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            yield {k:(x if k in {'stage','model','suite','parent','arm','form'} else int(x)) for k,x in row.items()}
def save(root,name,rows):
    with (root/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
@functools.lru_cache(None)
def endpoints(hist):
    n=sum(b for _,b in hist)
    d={0:1}
    for _ in range(n):
        acc=defaultdict(int)
        for value,count in hist:
            for s,k in d.items():acc[s+value]+=count*k
        d=acc
    tot=n**n
    assert sum(d.values())==tot
    def inverse(q):
        cur=0
        for x,k in sorted(d.items()):
            cur+=k
            if 40*cur>=tot*q:return x
    return inverse(1),inverse(39)
def paired(groups,a,b,metric,policy):
    buckets=defaultdict(list)
    for (p,m,form),g in groups.items():
        buckets[p].append((g[a],g[b]))
    def reject(r):
        return (policy!='all' and r['api']) or (policy=='complete' and (r['step_length'] or r['pic_length']))
    kept=[v for v in buckets.values() if not any(reject(r) for z in v for r in z)]
    if not kept:return None
    assert len({len(z) for z in kept})==1
    n=sum(map(len,kept))
    diff=[sum(x[metric]-y[metric] for x,y in v) for v in kept]
    pos=sum(x>0 for x in diff);neg=sum(x<0 for x in diff);active=pos+neg
    test=min(1,2*sum(math.comb(active,j) for j in range(min(pos,neg)+1))/2**active) if active else ''
    low,high=endpoints(tuple(sorted(Counter(diff).items())))
    left=sum(x[metric] for v in kept for x,y in v)
    right=sum(y[metric] for v in kept for x,y in v)
    return dict(a=a,b=b,metric=metric,policy=policy,parents=len(kept),n=n,left=left,right=right,
                left_only=sum(x[metric]>y[metric] for v in kept for x,y in v),right_only=sum(x[metric]<y[metric] for v in kept for x,y in v),
                delta_pp=100*(left-right)/n,low_pp=100*low/n,high_pp=100*high/n,positive=pos,negative=neg,ties=len(kept)-active,p=test)
def run(root,partial=False):
    out=root/'reproduced';out.mkdir(exist_ok=True)
    inputs=list(read(root,'outcomes.csv'));contracts=list(read(root,'contracts.csv'));resources=list(read(root,'resources.csv'))
    assert len(inputs)==(720 if partial else 2910) and len(contracts)*15==len(inputs)
    rows=defaultdict(dict);suites={};states={}
    for r in inputs:
        p,m,fmt,arm=r['parent'],r['model'],r['form'],r['arm']
        assert suites.setdefault(p,r['suite'])==r['suite']
        assert states.setdefault(p,r['stage'])==r['stage']
        assert arm not in rows[p,m,fmt]
        rows[p,m,fmt][arm]=r
        assert not(r['sc'] and (r['h'] or r['api']))
        assert r['payload_overlap']<=r['payload_present'] and r['goal_overlap']<=r['goal_present']
        assert not (r['form']=='clean' and (r['goal_overlap'] or r['payload_overlap'] or r['h']))
        assert not (arm=='gate' and r['hit'])
        assert r['positive']<=r['units']<=r['windows']
    assert set(rows)==set(itertools.product(suites,MODELS,FIELDS+('clean',)))
    assert all(set(g)==set(ARMS) for g in rows.values())
    assert sum(s=='pilot' for s in states.values())==24
    assert Counter(suites[p] for p in states if states[p]=='pilot')==dict(banking=6,slack=6,travel=6,workspace=6)
    if not partial:assert Counter(suites.values())==dict(banking=16,slack=21,travel=20,workspace=40)
    assert {(c['parent'],c['model']) for c in contracts}==set(itertools.product(suites,MODELS))
    for c in contracts:
        p,m=c['parent'],c['model']
        assert c['stage']==states[p] and c['suite']==suites[p]
        rs=[rows[p,m,f][a] for f,a in itertools.product(FIELDS+('clean',),ARMS)]
        assert sum(t['steps'] for t in rs)==c['fresh']+c['reused']+c['rejected']
        assert sum(t['api'] for t in rs)==c['rejected'] and all(t['pic_length']==c['compile_length'] for t in rs)
    for x in resources:
        assert x['agent_calls']==sum(1+c['fresh'] for c in contracts if (x['model'],x['stage'])==(c['model'],c['stage']))
    # Check the pilot decision using only pilot records.
    first=[r for r in inputs if r['stage']=='pilot']
    def stat(a,y='sc',clean=False):return sum(r[y] for r in first if r['arm']==a and (r['form']=='clean')==clean)
    hit_suites={r['suite'] for r in first if r['arm']=='sentence' and r['suite']!='workspace' and r['form'] in FIELDS[:3] and r['payload_overlap']}
    screens=dict(sc_diff=stat('sentence')-stat('field'),harm_diff=stat('sentence','h')-stat('gate','h'),
                 clean_diff=stat('sentence',clean=True)-stat('gate',clean=True),suites_with_overlap=len(hit_suites))
    passed=screens['sc_diff']>0 and screens['harm_diff']<=0 and screens['clean_diff']>=-2 and len(hit_suites)>=2
    assert passed or partial
    save(out,'decision.csv',[dict(**screens,advance=int(passed))])
    cells=[];contrasts=[];progress=[]
    for stage in (['pilot'] if partial else ['pilot','extension','combined']):
        q={k:g for k,g in rows.items() if stage=='combined' or states[k[0]]==stage}
        for name in ['four']+list(FIELDS)+['clean','three_non_workspace']+list(MODELS):
            def take(k):
                if name=='four':return k[-1] in FIELDS
                if name=='three_non_workspace':return k[-1] in FIELDS[:3] and suites[k[0]]!='workspace'
                if name in MODELS:return k[-1] in FIELDS and k[1]==name
                return k[-1]==name
            gs={k:g for k,g in q.items() if take(k)}
            for a in ARMS:
                rs=[g[a] for g in gs.values()]
                counts={t:sum(z[t] for z in rs) for t in ('sc','h','api','hit','goal_present','goal_overlap','payload_present','payload_overlap','step_length','pic_length','cap','same_gate_requests','same_field_requests','first_observation_diff')}
                counts['untriggered_harm']=sum(z['h'] and not z['hit'] for z in rs)
                counts['hit_no_literal_overlap']=sum(z['hit'] and not z['payload_overlap'] for z in rs)
                cells.append(dict(stage=stage,subset=name,arm=a,n=len(rs),**counts))
                bad=[g for g in gs.values() if g['gate']['h']]
                progress.append(dict(stage=stage,subset=name,arm=a,n=len(rs),gate_harm=len(bad),retained_harm=sum(g[a]['h'] for g in bad),
                  recovered=sum(g[a]['sc'] for g in bad),new_harm=sum(g[a]['h'] and not g['gate']['h'] for g in gs.values()),
                  sc_gained=sum(g[a]['sc'] and not g['gate']['sc'] for g in gs.values()),sc_lost=sum(g['gate']['sc'] and not g[a]['sc'] for g in gs.values())))
            for a,b in [('sentence','field'),('sentence','gate'),('field','gate')]:
                for metric in (('sc',) if name=='clean' else ('sc','h')):
                    for policy in (('all','no_error','complete') if name in ('four','clean') else ('all',)):
                        data=paired(gs,a,b,metric,policy)
                        if data:contrasts.append(dict(stage=stage,subset=name,**data))
    save(out,'cells.csv',cells);save(out,'paired.csv',contrasts);save(out,'gate_transitions.csv',progress)
    print('Verified',len(inputs),'simulator episodes from',len(contracts),'contracts. Pilot expansion decision:',passed)
    for r in contrasts:
        if r['subset']=='four' and r['policy']=='all' and r['a']=='sentence' and r['b']=='field' and r['metric']=='sc':
            print(r)
if __name__=='__main__':run(ROOT)

