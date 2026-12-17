from pathlib import Path
from screen import P,suites
import csv
read=lambda n:list(csv.DictReader((P/n).open(encoding='utf-8-sig')))
data=read('ledger.csv')
requests=read('requests.csv')
scores=read('screen.csv')
def get(d,b='all',s='all',m='all'):return next(r for r in d if (r['batch'],r['suite'],r['agent'])==(b,s,m))
def fmt(v):return f'{int(v):,}'
def tok(t):return f'{int(t)/1e6:.3f}'
def fields(z):
 return [fmt(z[k]) for k in ('episodes','charged_calls')]+[tok(z['charged_tokens']),fmt(z['errors'])]
def row(x):return ' & '.join(x)+r' \\'
def activity(z):return [fmt(z[k]) for k in ('step_attempts','new_responses_incl_PIC','reused_steps','rejected')]
full=get(data)
total=get(requests,'coupled')
t=r"""\paragraph{Units of observation}
Five experiments on the same 97 tasks use two agents, with @N@ separate trajectories in total (Table~\ref{tab:volume}). Per task and model the five designs contribute 7, 4, 24, 15 and 10 trajectories. We count only the primary fixed-window and intact comparisons, the template study, both classifier stages and the matched intervention. The masking, four-model, device and transfer studies are separate.

\begin{table*}[!t]
\centering
\caption{Experimental workload on AgentDojo. Both panels describe the same trajectories. Calls and tokens charge each run its own contract and all successful model requests even when a response was reused. DataFilter batches count as calls where applicable. Errors count interrupted episodes. The last three columns follow only the classifier editing arms in the indicated suite, with numerators counting positive decisions or at least one positive.}
\label{tab:volume}
\tableformat{8.25}{9.65}{4pt}
\fittable{\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Trajectories} & \multicolumn{2}{c}{Charged calls} & \multicolumn{2}{c}{Tokens (millions)} & \multicolumn{2}{c}{Errors}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Experiment & Granite & Qwen & Granite & Qwen & Granite & Qwen & Granite & Qwen\\
\midrule
"""
for b,name in [('fixed','Fixed window'),('intact','Intact'),('rules','Rules, six inputs'),('classifier','Classifier, five inputs'),('matched','Matched masks'),('all','Together')]:
 if b=='all':t+=r'\midrule'+'\n'
 x,y=[fields(get(data,b,'all',m)) if any(v['batch']==b and v['agent']==m for v in data) else ['---']*4 for m in ('Granite','Qwen')]
 t+=row([name]+sum([list(z) for z in zip(x,y)],[]))+'\n'
t+=r"""\bottomrule
\end{tabular}}
\par\medskip
\fittable{\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Suite & Tasks & Runs & Calls & Tokens (M) & Errors & Units & Outputs & Runs with a hit / assigned\\
\midrule
"""
for s,n in zip(suites+['all'],[16,21,20,40,97]):
 if s=='all':t+=r'\midrule'+'\n'
 u=next(r for r in scores if r['suite']==s and r['form']=='all' and r['arm']=='both')
 t+=row([s.title(),str(n)]+fields(get(data,'all',s))+[fmt(u[a])+'/'+fmt(u[b]) for a,b in [('positive','units'),('flagged_observations','observations'),('hit','episodes')]])+'\n'
t+=r"""\bottomrule
\end{tabular}}
\end{table*}

The last three experiments logged @STEPS@ agent requests and @PICS@ contract requests. These yielded @NEW@ fresh responses including contracts, @REUSED@ reused responses and @REJECTED@ failed logical requests, including cached failures. This accounting separates inference work from the per-run charges in Table~\ref{tab:volume}. We use the user task as the resampling unit."""
for k,v in zip(['N','STEPS','PICS','NEW','REUSED','REJECTED'],[full['episodes'],total['step_attempts'],total['PIC'],total['new_responses_incl_PIC'],total['reused_steps'],total['rejected']]):t=t.replace('@'+k+'@',fmt(v))
t=t.replace('The last three columns follow only','In the lower panel the last three columns follow only')
(P.parent/'scale.tex').write_text(t+'\n',encoding='utf8')

