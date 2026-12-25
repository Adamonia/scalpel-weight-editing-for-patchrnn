"""Write the weights and texts of the rounded encoder models in parts for the graphics card (gpu_enc.py)."""
import json,hashlib,sys
from lmcase import *
O='/mnt/user-data/outputs/gpu_enc/';lg=sys.argv[1];X,Y,labs,U=data(lg);X,Y=X[:2600],Y[:2600];m=base(lg);sd=m.state_dict();names=[f'l1_{lg}_{s}' for s in((0,1) if lg=='en' else (0,))]
own=set(torch.load(Z+names[0]+'.pt',weights_only=True,mmap=True))-{'old','count'};ix={};o=0;H=hashlib.sha256();C=24*2**20;buf=bytearray();n=0
def flush(last=False):
    global n,buf
    while len(buf)>=C or (last and buf): open(O+f'weights_{lg}.{n:02d}','wb').write(buf[:C]);del buf[:C];n+=1
def add(k,v):
    global o
    a=v.contiguous().numpy().astype(np.float32).tobytes();ix[k]=[o,list(v.shape)];H.update(a);buf.extend(a);o+=len(a);flush()
for k,v in sd.items():
    if k not in own: add('base.'+k,v)
for q in names:
    S=torch.load(Z+q+'.pt',weights_only=True,mmap=True)
    for k in sorted(own): add(q+'.'+k,S[k])
flush(True);json.dump(dict(lang=lg,models=names,vocab=sd['word.weight'].shape[0],classes=len(labs),pad=m.pad,layers=12,parts=n,sha256=H.hexdigest(),index=ix,tokens=[[int(i) for i in x] for x in X],labels_first_600=[int(i) for i in Y[:600]]),open(O+f'info_{lg}.json','w'));print(lg,n,'parts',o/1e6,'MB pad',m.pad,'classes',len(labs),'texts',len(X))
