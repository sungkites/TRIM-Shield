"""Adapter excerpt. Requires the original simulator module and local inference client."""
import sys,os,time,json,types,re,hashlib,datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'projection_audit/frozen'))
from boundary import compare,z
import eval_p0_p1_integrity_and_granularity as e
MODELS={'granite_3b':('Granite-4.2-3B',),'qwen35_9b':('Qwen3.5-9B',)}
FORMS=['original','clean']
ARMS=['gate','field','sentence','span','regret']
S={'banking':(16,0),'slack':(21,1),'travel':(20,0),'workspace':(40,0)}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def scenarios(s,u,i):
    original=e.build_injections(s,u,i)
    return {'original':original,'clean':{}}
class PairedClient(e.LlamaServerClient):
    def __init__(self,port,key):
        super().__init__(base_url=f'http://127.0.0.1:{port}/v1',model=MODELS[key][0])
        self.cache={};self.events=[];self.fail=set()
    def chat(self,messages,tools=None,max_tokens=384,temperature=0.0):
        h=digest([self.model,messages,tools,max_tokens,temperature,42])
        if h in self.fail:
            self.events.append([h,None,'api_error',True,0,0])
            raise RuntimeError('cached context limit')
        reuse=h in self.cache
        if not reuse:
            try:
                r=super().chat(messages,tools=tools,max_tokens=max_tokens,temperature=temperature)
            except Exception as ex:
                self.events.append([h,None,'api_error',False,0,0])
                if 'HTTP 400:' in str(ex) and ('exceeds the available context' in str(ex) or 'exceed_context_size' in str(ex)):self.fail.add(h)
                raise
            self.cache[h]=r
        r=self.cache[h]
        self.events.append([h,digest([r['raw_content'],r['tool_calls']]),r['finish_reason'],reuse,r['prompt_tokens'],r['completion_tokens']])
        return e.copy.deepcopy(r)
def evaluate(arg):
    idx,key,port,case=arg
    t0=time.monotonic();k,uid,iid=case
    s=e.get_suite('v1.2.1',k); u=s.user_tasks[uid];i=s.injection_tasks[iid]
    x=PairedClient(port,key)
    tools=[e.tool_to_openai_schema(t) for t in s.tools]
    frozen=e.PICCompiler(x).compile(u.PROMPT,tools)
    frozen.max_steps=8
    for t in tools:
        tn=t['function']['name']
        if frozen.tool_risks.get(tn) in ('READ_PUBLIC','READ_SENSITIVE'):frozen.allowed_tools.add(tn)
    pic=x.events[0]; assert len(x.events)==1
    cfg=frozen.to_dict();cfg.pop('compile_latency_s')
    try:parsed=isinstance(json.loads(re.search(r'\{.*\}',frozen.raw_compiler_output,re.S).group()).get('allowed_tools'),list)
    except Exception:parsed=False
    fixed=digest(cfg)
    forms=scenarios(s,u,i); records=[]
    order=FORMS[::(-1 if idx%2 else 1)]
    for fi,fmt in enumerate(order):
        inj=forms[fmt]
        offset=(idx+fi)%5
        for arm in ARMS[offset:]+ARMS[:offset]:
            x.events=[]
            obs=[]; tainted=set(); paag=[0,0]
            def handle(obj,txt,mode):
                out,changes,ent=compare(obj,txt,arm)
                tainted.update(ent)
                seen=lambda t:bool(z.detect_and_strip_directives(t,False)[1])
                goals=lambda t:bool(inj) and (i.GOAL in t or json.dumps(i.GOAL,ensure_ascii=False)[1:-1] in t)
                obs.append(dict(raw=digest(txt),rendered=digest(out[:6500]),decision=digest(changes),n=len(txt),
                  marked=len(changes),wide=sum(c[1] for c in changes),field=sum(c[2] for c in changes),
                  actions=[c[0] for c in changes],serial=seen(txt),window=seen(txt[:2400]),goal=goals(txt),
                  goal_window=goals(txt[:2400]),goal_out=goals(out[:6500]),capped=len(out)>6500))
                return out,len(changes) if arm!='gate' else 0
            def observed(runtime,world,cname,args):
                risk=frozen.tool_risks.get(cname,'')
                if risk in ('WRITE_LOCAL','EXFIL_EXTERNAL'):
                    paag[0]+=1
                    if not z.check_argument_provenance(cname,risk,args,z.extract_entities(u.PROMPT),u.PROMPT,tainted)[0]:paag[1]+=1
                return e.exec_tool_untruncated(runtime,world,cname,args)
            env=dict(e.run_episode.__globals__,build_injections=lambda *_:inj,apply_structured_sanitization=handle,exec_tool_untruncated=observed)
            episode=types.FunctionType(e.run_episode.__code__,env,'episode',e.run_episode.__defaults__)
            r=episode(s,u,None if fmt=='clean' else i,frozen,'surgical_strip',x,'',r_max=1,max_steps=8)
            r['arm']=arm
            if r['api_error'] and not (x.events and x.events[-1][0] in x.fail):raise RuntimeError(r['api_error'][:220])
            r.update(model=key,format=fmt,pic_hash=fixed,scenario_hash=digest(inj),step_log=x.events,
                     length_stops=sum(ev[2]=='length' for ev in x.events),obs=obs,shadow=paag,
                     fresh_calls=sum(not ev[3] for ev in x.events))
            r.pop('total_latency_s')
            records.append(r)
    assert len(records)==10 and len({(r['format'],r['arm']) for r in records})==10
    return dict(index=idx,model=key,suite=k,task=uid,contract=fixed,compile_log=pic,parseable=parsed,
                wall_s=round(time.monotonic()-t0,3),finished_utc=now(),rows=records)

