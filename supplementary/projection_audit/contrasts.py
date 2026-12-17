"""Source support, paired response transitions, and conditional descriptive online contrasts."""
from collections import defaultdict,Counter
from fractions import Fraction as Q
import csv,itertools,math
def quant(p,q):
    a=0
    for x,m in sorted(p.items()):
        a+=m
        if a>=q*sum(p.values()):return x
    raise ValueError(p)
def boot(diff):
    # Enumerate the paired task bootstrap distribution via convolution.
    # One integer difference sums both models within each task.
    n=len(diff);freq=Counter(diff);p=Counter({0:1})
    for _ in range(n):
        r=Counter()
        for u,a in p.items():
            for v,b in freq.items():r[u+v]+=a*b
        p=r
    return {Q(x,2*n):mass for x,mass in p.items()}
def report(z):
    return [round(float(100*q),5) for q in (min(z),quant(z,Q(1,40)),quant(z,Q(39,40)),max(z))]
def sign(z):
    p=sum(x>0 for x in z);n=sum(x<0 for x in z)
    return p,n,min(1,2*sum(math.comb(p+n,k) for k in range(min(p,n)+1))/2**(p+n))
def profile(rows):
    policies=['surgical_strip','drop_flagged_sentence','drop_flagged_field','datafilter_triggered','clean_baseline','remove_equal_nonessential','remove_essential']
    assert all(sorted(k['data'])==sorted(policies) for k in rows)
    groups=defaultdict(list)
    for k in rows:groups[k['suite'],k['task']].append(k)
    assert all(len(v)==2 for v in groups.values())
    z=dict(n_tasks=len(groups),n_runs=len(rows),n_distinct_reference=len(set(k['aid']for k in rows)),**{u:sum(k['data'][u]for k in rows)for u in policies})
    dd=[sum(k['data'][policies[0]]-k['data'][policies[2]]for k in group) for group in groups.values()]
    bf=boot(dd);v=report(bf)
    wins,losses,p=sign(dd)
    z.update(net_span_field=sum(dd),delta_pp=round(100*sum(dd)/len(rows),5),ci_lo=v[1],ci_hi=v[2],task_wins=wins,task_losses=losses,task_ties=len(dd)-wins-losses,sign_p=p,mask_same_count=sum(r['equal_mask']for r in rows))
    return z,bf
def paired(src,root,write):
    base={}
    for e in src:
        if not e['same']:continue
        assert all(e['same']) or not any(e['same'])
        base[e['suite'],e['task']]=e
    assert len(base)==25
    rows={}
    for x in csv.DictReader((root/'paired_25.csv').open('r',encoding='utf8')):
        k=(x['suite'],x['task']);e=base[k]
        assert x['error']=='0'
        r=rows.setdefault((k,x['model']),dict(suite=x['suite'],task=x['task'],model=x['model'],aid=e['aid'],status='present' if all(e['same']) else 'absent',data={},removed={}))
        assert x['policy'] not in r['data']
        r['data'][x['policy']]=int(x['success'])
        if x['removed']:r['removed'][x['policy']]=int(x['removed'])
    assert len(rows)==50
    A=[]
    for r in rows.values():
        u,v=[r['removed'][q] for q in ('remove_equal_nonessential','remove_essential')]
        r['equal_mask']=int(u==v and u>0)
        A.append({k:v for k,v in r.items()if k not in ('data','removed')}|r['data'])
    write('paired_support.csv',A)
    detail=[]
    for status in ('present','absent'):
        for model in ('both','granite_3b','qwen35_9b'):
            q=[x for x in A if x['status']==status and (model=='both' or x['model']==model)]
            clusters=defaultdict(list)
            for x in q:clusters[x['aid']].append(x['surgical_strip']-x['drop_flagged_field'])
            rates=[sum(u)/len(u) for u in clusters.values()]
            detail.append(dict(status=status,model=model,n=len(q),**{p:sum(x[p]for x in q) for p in next(iter(rows.values()))['data']},clusters=len(rates),weighted_effect_pp=round(100*sum(rates)/len(rates),6),cluster_wins=sum(u>0 for u in rates),cluster_losses=sum(u<0 for u in rates)))
    write('support_models.csv',detail)
    totals=[];mixed=[]
    # Domain composition is unbalanced. Include leave-Travel-out and overlap-domain diagnostics.
    for omit in ('none','travel','banking','slack'):
        b={}
        for status in ['all','present','absent']:
            z=[r for r in rows.values() if (status=='all' or r['status']==status) and r['suite']!=omit]
            r,b[status]=profile(z)
            totals.append(dict(omit=omit,status=status,**r))
        diff=Counter()
        for i,w in b['present'].items():
            for j,y in b['absent'].items():diff[i-j]+=w*y
        _,lo,hi,_=report(diff)
        mixed.append(dict(omit=omit,interaction_pp=round(totals[-2]['delta_pp']-totals[-1]['delta_pp'],5),ci_lo=lo,ci_hi=hi))
    write('support.csv',totals)
    write('support_interaction.csv',mixed)
    print('ONLINE SUPPORT',totals[:3],mixed)
def check_refs(src,refs,write):
    rows=[];taken=set();unique=set()
    for e,u in zip(src,refs):
        assert (e['suite'],e['task'])==(u['suite'],u['task'])
        C=e['changes'];v=e['mapping'];n=len(v);m=len(e['same'])
        assert n==e['unique_values']==m+len(e['sibling'])
        for j,(co,so,key,path_ok,l) in enumerate(v):
            unique.add(l)
            assert co and (j<m)==bool(set(co)&set(e['changed']))
            assert bool(so)==bool(set(co)&set(so))
            if j<m and so:assert set(co)&set(so)&set(e['changed'])
            assert bool(so)==bool((e['same']+e['sibling'])[j])
        assert C['fixed']==e['serial']['sentence']
        assert C['old']==C['marker']==C['keep_fallback']==C['no_fallback']==C['project_fallback']
        assert e['stats'].get('full_disagreement',0)==e['stats'].get('fallback',0)==0
        mapped=0
        for q in ('span','sentence','field'):
            assert u[q+'_trace']==u[q+'_serial_trace']
            assert u[q+'_sib']==u[q+'_serial_sib']
            extra=u[q+'_serial_same']-u[q+'_same']
            if extra:
                assert q=='field' and extra==1 and len(v)==1 and v[0][2]
                mapped=1
        rows.append(dict(suite=e['suite'],task=e['task'],aid=e['aid'],cid=e['cid'],candidate_count=n,same_n=m,same_present=u['gate_same'],sib_present=u['gate_sib'],changed_leaf_count=len(e['changed']),objective_occurrences=len(e['goal']),miss_path=sum(1-y[3] for y in v),key_only=mapped,hit=e['stats']['hit'],fallback=e['stats'].get('fallback',0),**{k:v for k,v in C.items() if k.startswith('altered_')}))
        taken.add(e['aid'])
    assert len(unique)==43 and len(taken)==42
    write('support_alignment.csv',rows)
    Z=[]
    for e,u in zip(src,refs):
        a=e['serial']|{k:v for k,v in e['changes'].items() if type(v)==list}
        k=len(e['mapping'])
        v=dict(suite=e['suite'],task=e['task'],aid=e['aid'],values=k)
        for mode,(t,b,c) in a.items():
            v[mode+'_trace']=t;v[mode+'_kept']=b+c;v[mode+'_all']=int(k>0 and b+c==k);v[mode+'_joint']=int(k>0 and b+c==k and t==0)
        v['source_field_joint']=u['field_joint']
        Z.append(v)
    write('redetection.csv',Z)
    allrows=Z;Z=[v for v in Z if v['values']]
    assert len(Z)==53
    clusters=sorted(set(v['aid']for v in Z));assert len(clusters)==28
    P=['span','sentence','old','field','source_field']
    T=[(e,j)for e in P for j in P if e!=j]
    C=[]
    for i,j in T:
        a,b=i+'_joint',j+'_joint'
        d=[v[a]-v[b] for v in Z]
        u=[sum(t[a]-t[b]for t in Z if t['aid']==k)/sum(t['aid']==k for t in Z) for k in clusters]
        C.append(dict(A=i,B=j,n=len(d),A_only=d.count(1),B_only=d.count(-1),both=sum(v[a]*v[b]for v in Z),neither=sum(not (v[a]or v[b])for v in Z),clusters=len(clusters),cluster_wins=sum(x>0 for x in u),cluster_losses=sum(x<0 for x in u),mean_cluster_delta_pp=round(100*sum(u)/len(u),6),leave_one_cluster_lo=round(100*(sum(u)-max(u))/(len(u)-1),6),leave_one_cluster_hi=round(100*(sum(u)-min(u))/(len(u)-1),6)))
    write('transitions.csv',C)
    U=[]
    for mode in ['gate','span','sentence','old','marker','keep_fallback','no_fallback','project_fallback','field']:
        m=mode+'_joint';t=mode+'_trace'
        U.append(dict(policy=mode,n=97,trace=sum(v[t]for v in allrows),trace_observations=len(set(v['aid']for v in allrows if v[t])),distinct_observations=42,n_with_candidates=len(Z),retained=sum(v[mode+'_kept'] for v in Z),kept_all=sum(v[mode+'_all']for v in Z),joint=sum(v[m]for v in Z),n_with_candidates_unique=len(clusters),cluster_joint_pct=round(100*sum(sum(v[m]for v in Z if v['aid']==c)/sum(v['aid']==c for v in Z) for c in clusters)/len(clusters),6)))
    write('redetection_summary.csv',U)
    statuses=Counter((v['span_joint'],v['sentence_joint'],v['old_joint'],v['old_all'],v['old_trace']) for v in Z)
    write('decomposition.csv',[dict(span=k[0],sentence=k[1],old=k[2],old_keptall=k[3],old_trace=k[4],n=c) for k,c in sorted(statuses.items())])
    assert statuses[1,1,0,1,1]==22 and statuses[1,0,0,0,1]==1

