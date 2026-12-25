"""Study 14: which model each session gets. B: round-4 models again (u..). C: new models, free choice (v..). A: language models (w..). Names carry no information."""
import random;R4={'d1':'t02','x':0};CB=[(c,k) for c in('d1','d2','d3','d4','d5','d6','d7') for k in(1,2)];random.Random(141).shuffle(CB)
CC={'c1a':('P:mobilenetv2_100:7',0),'c1b':('P:efficientnet_lite0:7',0),'c2a':('B',5),'c2b':('B',6),'c3a':('C',4),'c3b':('C',5),'c4a':('D:sub',2),'c4b':('D:char',2),'c5a':('E',5),'c5b':('E',6),'c6a':('F',5),'c6b':('F',6),'c7a':('G',5),'c7b':('G',6)}
VC=list(CC);random.Random(142).shuffle(VC)
RUN={f'u{i+1:02d}':('B',)+x for i,x in enumerate(CB)}|{f'v{i+1:02d}':('C',c) for i,c in enumerate(VC)}
try: import json;RUN|={k:tuple(v) for k,v in json.load(open('/home/claude/zoo/runs14A.json')).items()}
except FileNotFoundError: pass
def blind(r):
    import numpy as np;p,c,*_=RUN[r]
    if p=='B': import blind11;m,fw,X,y,sp,_=blind11.blind(c);return m,fw,X,y,sp
    if p=='C': from study7 import get;m,fw,X,y,sp,_=get(*CC[c]);n=sum(sp);return m,fw,X[:n],np.asarray(y[:n]),sp
    import lmcase;return lmcase.case(c)
def kind(r): return RUN[r][1].split('_')[0][:2]
