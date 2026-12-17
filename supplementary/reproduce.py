"""Offline recalculation. All files are used relative to this script."""
import sys,subprocess,hashlib,tempfile,shutil
from pathlib import Path
p=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
 assert __debug__ and sys.version_info>=(3,10)
 import numpy
 for line in (p/'SHA256SUMS.txt').read_text().splitlines():
  h,n=line.split('  ',1)
  assert sha(p/n)==h,n
 with tempfile.TemporaryDirectory(prefix='trim_') as td:
  base=Path(td)/'test';shutil.copytree(p,base)
  jobs=['historical/run_all.py','analysis/recompute.py','analysis/intact/check_intact.py','projection_audit/run.py','external/reproduce.py reproduced','robust/envelopes.py','robust/calibration.py','robust/game.py','matched/recompute.py','matched/detail.py','matched/checks.py','scale/screen.py','scale/ledger.py','scale/render.py','plots/data.py','clean/reproduce.py','table1.py','calendar_test.py','divergence.py','replay.py']
  for line in jobs:
   proc,*args=line.split()
   f=base/proc
   print('Running',line,flush=True)
   subprocess.run([sys.executable,'-B',f.name,*args],cwd=f.parent,check=True)
  import csv
  def rows(fn):
   with fn.open(encoding='utf-8-sig',newline='') as fh:return list(csv.reader(fh))
  count=0
  for d in ['analysis','projection_audit/tables','external/tables','robust','matched','scale','plots','clean']:
   for f in sorted((p/d).rglob('*.csv')):
    g=base/f.relative_to(p) if d!='external/tables' else base/'external'/'reproduced'/f.name
    assert rows(g)==rows(f),f
    count+=1
  for f in sorted(p.glob("*.csv")):
   assert rows(base/f.name)==rows(f),f
   count+=1
  for n in ['matched/summary.json','scale.tex','table1.tex']:
   assert (base/n).read_text(encoding='utf8')==(p/n).read_text(encoding='utf8'),n
  print('OK. Checked all manifest entries and',count,'CSV files including shared inputs.')
if __name__=='__main__':main()

