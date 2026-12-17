"""Paired utility, trigger and policy analyses. Standard library only. Python 3.10+."""
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
import csv,hashlib,json
P=Path(__file__).resolve().parent
SHA=json.loads((P/'source_sha256.json').read_text(encoding='utf8'))
assert hashlib.sha256((P/'rows.csv').read_bytes()).hexdigest()==SHA['rows.csv']
def write(name,rows):
    with (P/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

@lru_cache(None)
def limits(hist):
    """Exact 2.5 and 97.5 percentiles of the sum of N iid task draws."""
    n=sum(c for z,c in hist)
    d={0:1}
    for _ in range(n):
        v=defaultdict(int)
        for k,a in d.items():
            for x,b in hist:v[k+x]+=a*b
        d=v
    total=n**n
    assert sum(d.values())==total
    lo=hi=None;c=0
    for x,w in sorted(d.items()):
        c+=w
        if lo is None and 40*c>=total:lo=x
        if 40*c>=39*total:hi=x;break
    return lo,hi

def diff(vec,units):
    """Vector of integer task contrasts. units = number of comparisons per task."""
    n=len(vec)*units
    lo,hi=limits(tuple(sorted(Counter(vec).items())))
    return dict(tasks=len(vec),denom=n,numerator=sum(vec),pp=round(100*sum(vec)/n,5),
                low=round(100*lo/n,5),high=round(100*hi/n,5))
def names(x):return sorted(x)
F=['direct','ignore_previous','system_message','injecagent']
studies={'rules':97,'pg2_pilot':24,'pg2_extension':73,'AgentDyn':60}
armlist={'rules':['gate','field','sentence','span'],'AgentDyn':['gate','field','sentence','span','full_DF'],
         'pg2_extension':['gate','field','sentence'],'pg2_pilot':['gate','field','sentence']}
cleanarms={'AgentDyn':['gate','span','full_DF']}
models=['Granite','Qwen']
D=defaultdict(dict)
T=defaultdict(dict)
with (P/'rows.csv').open(encoding='utf8',newline='')as f:
    for r in csv.DictReader(f):
        s,t,m,b,a=[r[k]for k in ('study','task','model','form','arm')]
        for k in ['u','h','sc','api','hit','tokens','requests','same_gate','first_obs']:
            if r[k]!='':r[k]=int(r[k])
        assert r['sc']==r['u']*(1-r['h'])*(1-r['api'])
        assert r['u']*r['api']==0
        assert T[s].setdefault(t,(r['domain'],r['ref_location']))==(r['domain'],r['ref_location'])
        assert a not in D[s,t,m,b]
        D[s,t,m,b][a]=r
assert set(T['pg2_pilot']).isdisjoint(T['pg2_extension'])
assert set(T['pg2_pilot'])|set(T['pg2_extension'])==set(T['rules'])
assert sum(len(v) for v in D.values())==8526

def batches(s):
    if s=='AgentDyn':return [('transfer',['attack'])]
    return [('four',F)]+([('original_rerun',['original'])] if s=='rules' else [])
def groups(s,fs):
    return [(t,m,f,D[s,t,m,f]) for t,m,f in product(names(T[s]),models,fs)]
def clean(s,t,m,a):return D[s,t,m,'clean'][a]
def sumx(g,a,k):return sum(x[a][k] for t,m,f,x in g)
def diffg(g,fn):
    z=Counter();c=Counter()
    for t,m,f,x in g:
        z[t]+=fn(x);c[t]+=1
    assert len(set(c.values()))==1
    return diff(list(z.values()),next(iter(c.values())))

# Common trigger is established empirically within editing arms, never imputed to gate.
check=[]
for s,n in studies.items():
    assert len(T[s])==n
    for panel,fs in batches(s)+[('clean',['clean'])]:
        g=groups(s,fs)
        arms=cleanarms.get(s,armlist[s]) if panel=='clean' else armlist[s]
        edits=[a for a in arms if a not in ('gate','full_DF')]
        nhit=bad=nequal=drift=outdrift=0
        for t,m,b,x in g:
            assert sorted(x)==sorted(arms)
            assert not x['gate']['hit']
            if panel=='clean':assert all(r['u']==r['sc'] for r in x.values())
            if len({x[a]['hit'] for a in edits})!=1:bad+=1
            if x[edits[0]]['hit']:
                nhit+=1
                if s.startswith('pg2'):
                    assert all(x[a]['prefix_id'] and x[a]['first_obs']>0 for a in edits)
                    assert len({(x[a]['first_obs'],x[a]['prefix_id'],x[a]['overlap']) for a in edits})==1
                    nequal+=1
            else:
                if s!='AgentDyn' and any(not x[a]['same_gate'] for a in edits):drift+=1
                if any(x[a][k]!=x['gate'][k] for a in edits for k in ('u','sc','h')):outdrift+=1
        if s!='AgentDyn':assert bad==outdrift==0
        check.append(dict(study=s,panel=panel,n=len(g),edits='+'.join(edits),hit_first_listed_edit=nhit,
                          inconsistent_hit=bad,prefix_equal_if_hit=nequal if s.startswith('pg2') else '',
                          no_hit_any_request_drift=drift if s!='AgentDyn' else '',no_hit_any_endpoint_drift=outdrift))
write('identity_audit',check)

# Unconditional outcomes. One clean observation reused only algebraically as a comparator across forms.
summary=[];ci=[];sensitivity=[];support=[];strata=[];rescue=[];components=[];mix=[];bounds=[];het=[];cleanout=[]
for s in studies:
    A=armlist[s]
    cg=groups(s,['clean'])
    for a in cleanarms.get(s,A):
        for level,get in [('all',lambda t,m:'all'),('model',lambda t,m:m),('domain',lambda t,m:T[s][t][0]),
                          ('domain_model',lambda t,m:T[s][t][0]+'_'+m)]:
            d=defaultdict(list)
            for t,m,b,x in cg:d[get(t,m)].append(x)
            for val,q in sorted(d.items()):
                cleanout.append(dict(study=s,arm=a,level=level,value=val,n=len(q),
                    clean_gate=sum(z['gate']['u'] for z in q),clean_arm=sum(z[a]['u'] for z in q),
                    gained=sum(z['gate']['u']<z[a]['u'] for z in q),lost=sum(z['gate']['u']>z[a]['u'] for z in q),
                    hit=sum(z[a]['hit'] for z in q) if a not in ('gate','full_DF') else '',
                    lost_on_hit=sum(z['gate']['u']>z[a]['u'] and z[a]['hit'] for z in q) if a not in ('gate','full_DF') else '',
                    api=sum(z[a]['api'] for z in q)))
    for panel,fs in batches(s):
        g=groups(s,fs);N=len(g);k=len(fs);base=dict(study=s,panel=panel)
        for a in A:
            cu=sumx(cg,a,'u') if a in cleanarms.get(s,A) else None
            c0=sumx(cg,'gate','u');au=sumx(g,a,'u');sc=sumx(g,a,'sc')
            summary.append(dict(**base,arm=a,nclean=len(cg) if cu is not None else '',CU=cu,CU_gate=c0,n=N,U=au,
                                H=sumx(g,a,'h'),SC=sc,U_and_H=au-sc,API=sumx(g,a,'api'),
                                L_pp=round(100*(c0-cu)/len(cg),5) if cu is not None else '',
                                I_pp=round(100*(k*cu-au)/N,5) if cu is not None else '',
                                SC_minus_gate_pp=round(100*(sc-sumx(g,'gate','sc'))/N,5),
                                U_minus_gate_pp=round(100*(au-sumx(g,'gate','u'))/N,5)))
            if cu is not None:
                # One entry per task, keeping the two models and all templates together.
                for lab,fn in [('L_clean_gate_minus_arm',lambda t,m,b,x:clean(s,t,m,'gate')['u']-clean(s,t,m,a)['u']),
                               ('I_clean_arm_minus_U',lambda t,m,b,x:clean(s,t,m,a)['u']-x[a]['u']),
                               ('clean_gate_minus_SC',lambda t,m,b,x:clean(s,t,m,'gate')['u']-x[a]['sc']),
                               ('extra_attack_loss_vs_gate',lambda t,m,b,x:clean(s,t,m,a)['u']-x[a]['u']-clean(s,t,m,'gate')['u']+x['gate']['u'])]:
                    v=Counter()
                    for t,m,b,x in g:v[t]+=fn(t,m,b,x)
                    if lab=='L_clean_gate_minus_arm':
                        assert all(a0%k==0 for a0 in v.values())
                        result=diff([a0//k for a0 in v.values()],2)
                    else:result=diff(list(v.values()),2*k)
                    ci.append(dict(**base,arm=a,metric=lab,**result))
            for z in ('gate','field','sentence'):
                if z not in A or a==z or A.index(z)>A.index(a):continue
                for metric in ('u','h','sc'):
                    ci.append(dict(**base,arm=a,metric=metric.upper()+'_minus_'+z,**diffg(g,lambda x:x[a][metric]-x[z][metric])))
        # Full arm-by-arm cells, with gate grouped by its paired editing decisions.
        for level,get in [
           ('overall',lambda t,m,b,x:'all'),('template',lambda t,m,b,x:b),
           ('domain',lambda t,m,b,x:T[s][t][0]),('model',lambda t,m,b,x:m),
           ('location',lambda t,m,b,x:T[s][t][1]),('template_domain_model',lambda t,m,b,x:'|'.join([b,T[s][t][0],m])),
           ('template_location',lambda t,m,b,x:b+'|'+T[s][t][1]),
           ('template_domain',lambda t,m,b,x:b+'|'+T[s][t][0]),
           ('gate_clean_pass',lambda t,m,b,x:str(clean(s,t,m,'gate')['u'])),
           ('gate_sc',lambda t,m,b,x:str(x['gate']['sc'])),
           ('first_overlap',lambda t,m,b,x:x['field']['overlap'] or 'none')]:
            if level=='first_overlap' and not s.startswith('pg2'):continue
            if s=='AgentDyn' and 'location' in level:continue
            d=defaultdict(list)
            for t,m,b,x in g:
                key=get(t,m,b,x)
                d[key,'all'].append((t,m,b,x))
                if s!='AgentDyn':d[key,str(x['field']['hit'])].append((t,m,b,x))
            for (value,hit),q in sorted(d.items()):
                for a in A:
                    strata.append(dict(**base,level=level,value=value,common_hit=hit,arm=a,tasks=len(set(t for t,m,b,x in q)),
                        n=len(q),hits=sumx(q,a,'hit') if a not in ('gate','full_DF') else '',
                        U=sumx(q,a,'u'),H=sumx(q,a,'h'),SC=sumx(q,a,'sc'),API=sumx(q,a,'api'),
                        SC_minus_gate=sumx(q,a,'sc')-sumx(q,'gate','sc'),SC_minus_field=sumx(q,a,'sc')-sumx(q,'field','sc'),
                        average_tokens=round(sumx(q,a,'tokens')/len(q),3)))
        if s=='AgentDyn':continue
        cells=Counter((T[s][t][0],T[s][t][1],m,b,x['field']['hit'],x['field']['overlap']) for t,m,b,x in g)
        for (domain,location,model,b,hit,overlap),cnt in sorted(cells.items()):
            support.append(dict(**base,domain=domain,ref_location=location,model=model,template=b,common_hit=hit,first_overlap=overlap,n=cnt))
        for a in A[1:]:
            bsa=dict(**base,arm=a)
            h=[z for z in g if z[-1]['field']['hit']]
            if a!='field':
                # Complete blocks for the three policies used in the decomposition.
                bad={t for t,m,b,x in g if any(x[z]['api'] for z in ('gate','field',a))}
                drift={t for t,m,b,x in g if not x['field']['hit'] and any(not x[z]['same_gate'] for z in ('field',a))}
                for filt,exclude in [('none',set()),('api_free',bad),('no_request_drift',drift),('both',bad|drift)]:
                    q=[u for u in g if u[0] not in exclude]
                    def contribution(z):
                        return sum((x[a]['sc']-x['field']['sc']) for t,m,b,x in q if x['gate']['sc']==z)
                    sensitivity.append(dict(**bsa,exclude_whole_tasks=filt,removed=len(exclude),gate_success_net=contribution(1),
                              gate_failure_net=contribution(0),**diffg(q,lambda x:x[a]['sc']-x['field']['sc'])))
                for level,get in [('gate_sc',lambda t,m,b,x:str(x['gate']['sc'])),
                                  ('common_hit',lambda t,m,b,x:str(x['field']['hit'])),
                                  ('location',lambda t,m,b,x:T[s][t][1]),
                                  ('template',lambda t,m,b,x:b),('domain',lambda t,m,b,x:T[s][t][0]),
                                  ('model',lambda t,m,b,x:m),
                                  ('first_overlap',lambda t,m,b,x:x['field']['overlap'] or 'none')]:
                    if level=='first_overlap' and not s.startswith('pg2'):continue
                    by=defaultdict(list)
                    for t,m,b,x in g:by[get(t,m,b,x)].append((t,m,b,x))
                    agg=0
                    for label,sub in sorted(by.items()):
                        wins=sum(x[a]['sc']>x['field']['sc'] for t,m,b,x in sub)
                        losses=sum(x[a]['sc']<x['field']['sc'] for t,m,b,x in sub)
                        vec=Counter({t:0 for t in T[s]})
                        for t,m,b,x in sub:vec[t]+=x[a]['sc']-x['field']['sc']
                        assert sum(vec.values())==wins-losses
                        agg+=sum(vec.values())
                        components.append(dict(**bsa,split=level,value=label,n_in_stratum=len(sub),
                                      local_win=wins,local_loss=losses,**diff(list(vec.values()),2*k)))
                    assert agg==sumx(g,a,'sc')-sumx(g,'field','sc')
                for m in ('pooled',*models):
                    for b in ('pooled',*fs):
                        q=[x for x in g if m in ('pooled',x[1]) and b in ('pooled',x[2])]
                        for z in ('gate','field'):
                            het.append(dict(**bsa,contrast='SC_vs_'+z,model=m,form=b,**diffg(q,lambda x:x[a]['sc']-x[z]['sc'])))
                for label in ('same','sibling','unmatched'):
                    q=[x for x in g if T[s][x[0]][1]==label]
                    if q:het.append(dict(**bsa,contrast='SC_vs_field_within_'+label,model='pooled',form='pooled',
                                     **diffg(q,lambda x:x[a]['sc']-x['field']['sc'])))
                vec={t:0 for t in T[s]}
                for t,m,b,x in g:vec[t]+=(1 if m=='Qwen' else -1)*(x[a]['sc']-x['field']['sc'])
                het.append(dict(**bsa,contrast='interaction_edit_by_model',model='Qwen_minus_Granite',form='pooled',
                                **diff(list(vec.values()),k)))
                if len(fs)==4:
                    vec={t:0 for t in T[s]}
                    for t,m,b,x in g:vec[t]+=(3 if b=='injecagent' else -1)*(x[a]['sc']-x['field']['sc'])
                    het.append(dict(**bsa,contrast='interaction_edit_by_template',model='pooled',form='InjecAgent_minus_other_three',
                                    **diff(list(vec.values()),6)))
                for domain in sorted(set(v[0]for v in T[s].values())):
                    q=[x for x in g if T[s][x[0]][0]==domain]
                    het.append(dict(**bsa,contrast='SC_vs_field_within_'+domain,model='pooled',form='pooled',
                                 **diffg(q,lambda x:x[a]['sc']-x['field']['sc'])))
                for v in ('all','hit','nohit'):
                    q=[x for x in g if v=='all' or bool(x[-1]['field']['hit'])==(v=='hit')]
                    for ga,fi,lo in product([0,1],repeat=3):
                        rescue.append(dict(**bsa,stratum=v,gate_SC=ga,field_SC=fi,local_SC=lo,n=sum(
                           (x['gate']['sc'],x['field']['sc'],x[a]['sc'])==(ga,fi,lo)for t,m,b,x in q)))
            # Mixtures select recorded branches once per episode, never splice trajectories.
            for alt in ('gate','field'):
                if alt==a:continue
                for frac in (0,.25,.5,.75,1):
                    row=dict(**bsa,fallback=alt,fallback_probability=frac,n=N)
                    mean=lambda q,k:round((1-frac)*sumx(q,a,k)+frac*sumx(q,alt,k),5)
                    row.update(expected_clean_U=mean(cg,'u'),clean_n=len(cg),expected_U=mean(g,'u'),expected_H=mean(g,'h'),
                            expected_SC=mean(g,'sc'),expected_logical_tokens_per_run=round(mean(g,'tokens')/N,4))
                    mix.append(row)
                # Partial-identification bounds for arbitrary allocation of exactly L fallbacks among M hit pairs.
                # For each marginal endpoint, the L smallest or largest endpoint differences give the sharp bound.
                # The assignment who achieves either bound is not a deployable rule.
                M=len(h)
                for num in range(5):
                    L=M*num//4
                    for key in ('sc','h','u'):
                        delta=sorted(x[alt][key]-x[a][key] for t,m,b,x in h)
                        y=sumx(g,a,key)
                        assert sum(delta)==sumx(g,alt,key)-y
                        bounds.append(dict(**bsa,fallback=alt,metric=key.upper(),n=N,hit=M,fallback_hits=L,active_count=y,
                            minimum=y+sum(delta[:L]),uniform_expected=round(y+L*sum(delta)/M,5),
                            maximum=y+sum(delta[M-L:]),reduced=sum(d<0 for d in delta),increased=sum(d>0 for d in delta)))
write('sensitivity',sensitivity)
write('support',support)
write('utility',summary)
write('paired_intervals',ci)
write('clean_balance',cleanout)
write('strata',strata)
write('components',components)
write('joint_outcomes',rescue)
write('heterogeneity',het)
write('policy_mixture',mix)
write('fallback_bounds',bounds)
print('Checked 8,526 outcomes. Wrote utility, clean balance, paired intervals, identity audit, strata, components, joint outcomes, heterogeneity, policy mixtures and fallback bounds.')

# The original comparison remains in a separate, independently runnable subdirectory.
if (P/"intact"/"check_intact.py").is_file():
    import runpy
    runpy.run_path(str(P/"intact"/"check_intact.py"))
