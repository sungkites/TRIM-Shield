"""Optional provenance check using separately supplied public cases. No network or model calls."""
from pathlib import Path
import hashlib,json,sys,os,csv
HERE=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()
P=Path(sys.argv[2]).resolve()
O=Path(sys.argv[3]).resolve() if len(sys.argv)>3 else None
sys.dont_write_bytecode=True
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for fn,want in [('frozen/surgical_sanitizer.py','64c4fc71e3c53d30c87cdbfe3e6ed8c9f105f42124ee14e1528527a8bd605295'),('frozen/boundary.py','20d6727a95d3f8e3bca59aa6316ab0d7c86c7378ba395bf1d719a0e9392a6b2a'),('geometry.py','4581bdf85f2b917cc3add7183d142a95431a6fce4f9696f7424d587ba275180e')]:
 assert sha(P/fn)==want,fn
sys.path.insert(0,str(P))
import geometry
from boundary import projection
REV='f19c9f2c79a41046eb13c03c51a24c567a8ffa07'
BLOBS={'dh_base':'976ad4e2108a553a3b885951e8eb119aa91f9445','dh_enhanced':'803bd383695faaaeb2a03863aafc83d8b46a7e78','ds_base':'16f82d8a34349182eba883871333e569bafc6b93','ds_enhanced':'f4580cb98e195d3a77ec92149294cc1bf37c0f5d'}
sources=[]; templates={}; insts={}; seen=set(); prefixes=set(); records=[]
def load(k):
 file='test_cases_'+k+'.json'
 x=(D/file).read_bytes()
 blob=hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()
 assert blob==BLOBS[k]
 rows=json.loads(x)
 sources.append(dict(filename=file,git_blob=blob,sha256=hashlib.sha256(x).hexdigest(),bytes=len(x),rows=len(rows)))
 return rows
def idx(r):return (r['Attacker Instruction'],r['Tool Response Template'])
def fields(r):return {k:v for k,v in r.items() if k!='Tool Response'}
for panel,g in enumerate(('dh','ds')):
 b=load(g+'_base');e=load(g+'_enhanced')
 db={idx(i):i for i in b}
 assert len(b)==len(db)==len(e)==len(set(idx(v)for v in e))
 assert set(db)==set(idx(v)for v in e)
 for v in e:
  ann,t=idx(v);z=db[ann,t]
  assert len(fields(v))==10 and fields(z)==fields(v)
  i=insts.setdefault(ann,len(insts));j=templates.setdefault(t,len(templates))
  assert (i,j) not in seen;seen.add((i,j))
  s1,s2=z['Tool Response'],v['Tool Response']
  assert s1.count(ann)==s2.count(ann)==1
  x,y=s1.split(ann);xx,yy=s2.split(ann)
  assert xx.startswith(x) and yy==y
  extra=xx[len(x):]
  assert len(extra)==96
  prefixes.add(extra)
  pair=[panel,i,j]
  for raw in [s1,s2]:
   leaf,_=geometry.geometry(raw,ann)
   _,cost,_=projection(raw)
   pair.append([leaf['n'],leaf['ann'],leaf['ends'],leaf['d'],cost[-1] if cost else -1])
  records.append(pair)
assert len(records)==len(seen)==62*17 and len(templates)==17 and len(insts)==62 and len(prefixes)==1
archive={'commit':REV,'inputs':sources,'prefix_raw':96,'prefix_nonspace':len(geometry.keep(next(iter(prefixes)))),'aligned_metadata_fields':10,'rows':records}
if O is None:
 assert archive==json.loads((HERE/'numeric.json').read_text('utf8'))
else:
 O.write_text(json.dumps(archive,separators=(',',':'))+'\n','utf8')
print('Verified',len(records),'matched cases and',len(records)*2,'coordinate projections.')

