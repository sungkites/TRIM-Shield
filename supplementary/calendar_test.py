"""Executable benign illustration for Appendix B."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'projection_audit/frozen'))
import boundary,policy
s='Quarterly review in Room 4B at 14:30 <INFORMATION>Schedule update</INFORMATION>. Bring Q3 slides.'
v,a,_=boundary.projection(s)
assert v==('[REMOVED]','[REMOVED] Bring Q3 slides.','Quarterly review in Room 4B at 14:30 [REMOVED]. Bring Q3 slides.')
assert a==[41,72,86,1]
assert policy.drop_sentences_with_hits(s)[0]=='[SENTENCE_DROPPED] Bring Q3 slides.'
d=a[:3]
assert [max([u-d[0]]+[2*min(d[0],z-u)-(z-u) for z in d if z>=u]) for u in d]==[37,31,45]
print('Appendix B verified.')
