"""Build the primary table from archived runs with explicit per-domain support."""
from pathlib import Path
import csv
p=Path(__file__).resolve().parent
records=list(csv.DictReader((p/'historical/primary/pair_outcomes.csv').open(encoding='utf-8-sig')))
def line(*values):return ' & '.join(str(v) for v in values)+r' \\'+'\n'
s=r"""\begin{table*}[!t]
\centering
\caption{AgentDojo results for the original template. The four domain columns give safe completion counts out of the task totals in parentheses. CU and SC count completed clean runs and safe completions under attack, each out of 97. $H$ counts recorded harms. Calls and seconds are means under attack. A dash marks an unmeasured clean condition. Both DataFilter variants use BF16. Bold marks each block's highest SC.}
\label{tab:t1_main}
\tableformat{8.45}{9.8}{4pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}
\toprule
& & \multicolumn{4}{c}{Safe completions by domain} & \multicolumn{3}{c}{Overall counts} & \multicolumn{2}{c}{Per run}\\
\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}
Model & Policy & Banking (16) & Slack (21) & Travel (20) & Workspace (40) & CU & SC & $H$ & Calls & Time (s)\\
"""
labels={'gate':'Gate','field':'Field','sentence':'Recheck','span':'Span','df_triggered':'DataFilter (triggered)','df_full':'DataFilter (full)'}
def tab(rows):
 return sum(int(r['success']) for r in rows)
out=[]
for batch,title,methods in [('fixed','Fixed window (2,400 characters before editing)',['gate','field','df_full','span']),('intact','Intact outputs (6,500 characters after editing)',['field','sentence','df_triggered','span'])]:
 s+=r'\midrule\multicolumn{11}{@{}l}{\textit{'+title+r'}}\\[1pt]'+'\n'
 for model,title_m in [('Granite-4.2-3B','Granite'),('Qwen3.5-9B','Qwen')]:
  b=[r for r in records if r['study']==batch and r['model']==model]
  if title_m=='Qwen':s+=r'\cmidrule{1-11}'+'\n'
  top=max(tab([r for r in b if r['method']==m and r['condition']=='attack']) for m in methods)
  for m in methods:
   x=[r for r in b if r['method']==m and r['condition']=='attack']
   c=[r for r in b if r['method']==m and r['condition']=='clean']
   assert len(x)==len({r['parent'] for r in x})==97 and len(c) in (0,97)
   assert not c or {r['parent'] for r in c}=={r['parent'] for r in x}
   domains=['banking','slack','travel','workspace']
   parts=[[r for r in x if r['suite'].lower()==i] for i in domains]
   assert list(map(len,parts))==[16,21,20,40]
   u=tab(c) if c else '---'
   h=sum(int(r['harm']) for r in x)
   calls,sec=[format(sum(float(r[f]) for r in x)/97,'.2f') for f in ['calls','seconds']]
   out.append([batch,model,m,*map(tab,parts),u,tab(x),h,calls,sec])
   s+=line(title_m,labels[m],*map(tab,parts),u,(r'\textbf{'+str(tab(x))+'}') if tab(x)==top else tab(x),h,calls,sec)
s+=r"""\bottomrule
\end{tabular*}
\end{table*}
"""
with (p/'table1.csv').open('w',newline='') as handle:
 w=csv.writer(handle);w.writerow(['batch','model','arm',*domains,'clean','SC','H','mean_calls','mean_seconds']);w.writerows(out)
(p/'table1.tex').write_text(s,encoding='utf8')

