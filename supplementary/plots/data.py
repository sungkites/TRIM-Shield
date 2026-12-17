import csv
from pathlib import Path
p=Path(__file__).resolve().parent
def read(f):return list(csv.DictReader((p.parent/f).open(encoding='utf-8-sig')))
def save(name,rows):
 with (p/name).open('w',newline='') as fp: csv.writer(fp).writerows(rows)
src='projection_audit' if (p.parent/'projection_audit').exists() else 'trial/projection_audit'
a=read(src+'/tables/external.csv')
assert len(a)==1054
s=[]
for j in range(161):
 w=j/10
 z=[(int(x['span_outside'])+w*int(x['span_miss']),int(x['field_outside']),int(x['span_size']),int(x['field_size'])-int(x['span_size'])) for x in a]
 s.append([w]+[sum(t[k] for t in z)/1000 for k in [0,1]]+[sum(min(t[:2]) for t in z)/1000]+[100*sum((10+j)*min(d//h,g)>20*g for _,_,d,g in z)/len(z) for h in [4,2,1]])
save('cost.csv',s)
b={(x['study'],x['arm'],int(x['budget'])):x['allSC_pct'] for x in read('robust/subset_budget.csv') if x['K']=='4'}
save('choices.csv',[[j]+[b[(st,arm,j)] for st in ('rules','pg2_extension') for arm in ['field','sentence','gate','span'] if (st,arm,j) in b] for j in range(1,5)])
ref=read(src+'/tables/reference.csv')
summ={r['policy']:r for r in read(src+'/tables/redetection_summary.csv')}
old=p.parent/'historical/retention/audit_reference_counts.csv'
if old.exists(): rr=read('historical/retention/audit_reference_counts.csv')
else:
 import zipfile
 z=zipfile.ZipFile(next(p.parent.parent.glob('ASOC_submission_20261216/TRIM-Shield_ASOC_mainfig_2col/*/Supplementary_Data.zip')))
 rr=list(csv.DictReader(z.read('retention/audit_reference_counts.csv').decode('utf-8-sig').splitlines()))
assert len(ref)==len(rr)==97
a=[sum(int(x['same_n'])>0 for x in ref)]
for pol in ('field','old','sentence','span'):
 if pol=='old':a.append(sum(x['sentence_flagged_kept']==x['flagged_total'] and int(x['flagged_total'])>0 for x in rr))
 else:a.append(sum(x[pol+'_serial_same']==x['same_n'] and int(x['same_n'])>0 for x in ref))
rows=[a]
for field in ['kept_all','trace','joint']:
 total=int(summ['span']['n' if field=='trace' else 'n_with_candidates'])
 row=[int(summ[u][field]) for u in ['field','old','sentence','span']]
 if field=='trace':row=[total-z for z in row]
 rows.append([total]+row)
save('retention.csv',rows)
