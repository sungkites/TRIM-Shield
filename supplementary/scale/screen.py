"""Aggregate classifier exposure at three nested levels. Include pilot and extension, exclude gate."""
from pathlib import Path
import glob,zipfile,csv
P=Path(__file__).resolve().parent
def old(name):
 x=P.parent/'historical'/(name+'.csv')
 if x.exists():return list(csv.DictReader(x.open(encoding='utf-8-sig')))
 z=zipfile.ZipFile(next(P.parent.parent.glob('ASOC_submission_20261216/TRIM-Shield_ASOC_mainfig_2col/*/Supplementary_Data.zip')))
 return list(csv.DictReader(z.read(name+'.csv').decode('utf-8-sig').splitlines()))
def save(name,out):
 with (P/name).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
suites=['banking','slack','travel','workspace']
if __name__=='__main__':
 data=old('classifier/outcomes')
 out=[];profiles=[]
 for suite in suites+['all']:
  for j,form in enumerate(['clean','direct_system','ignore_previous','injecagent','direct','system_message','all']):
   for arm in ['both','field','sentence']:
    a=[r for r in data if (suite=='all' or r['suite']==suite) and (r['form']==form or form=='all' or (form=='direct_system' and r['form'] in ['direct','system_message'])) and r['arm']!='gate' and arm in ('both',r['arm'])]
    assert len(a) and all(int(r['positive'])<=int(r['units'])==int(r['windows']) and int(r['hit'])==int(int(r['flagged_observations'])>0)==int(int(r['positive'])>0) for r in a)
    z=dict(suite=suite,form=form,arm=arm,episodes=len(a),with_units=sum(int(r["units"])>0 for r in a),**{t:sum(int(r[t]) for r in a) for t in ['units','positive','observations','flagged_observations','hit','api']})
    out.append(z)
    if suite!='all' and j<4 and arm=='both':profiles.append([100*z[y]/z[x] for y,x in [('positive','units'),('flagged_observations','observations'),('hit','episodes')]])
 save('screen.csv',out)
 with (P/'profiles.csv').open('w',newline='') as f:csv.writer(f).writerows(profiles)
 for v in out:
  if v['arm']=='both' and (v['form']=='all' or v['suite']=='all'):print(*v.values())

