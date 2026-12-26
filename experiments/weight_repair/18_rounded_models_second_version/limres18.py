"""Study 18, upper limits for the photograph models: the weights from GPTQ and AdaRound (lim18.py), with and without new batch-norm statistics; best option on guard accuracy, then holdout accuracy. For description only."""
import sys,json;from photo18 import *;from stat6 import mc;torch.set_num_threads(2);Q='/mnt/user-data/uploads/scalpel_runs/gpu_q/';A=lambda p,y:100*float(np.mean(p==y));R={}
S={'p1':'z02','p2':'z14','p3':'z08','p4':'z03','p5':'z15','p6':'z07'}
for c in sys.argv[1:]:
    a,bits,b=CASE[c];X,y=data(b);z=np.load(Q+f'lim_{c}.npz');G=slice(300,600);H=slice(600,None);O={}
    for h in sorted({k.split('|')[0] for k in z.files}):
        m=rounded(original(a,b),bits);P=dict(m.named_modules())
        with torch.no_grad():
            for k in z.files:
                if k.startswith(h+'|'): P[k.split('|')[1]].weight.data.copy_(torch.from_numpy(z[k]))
        O[h]=logits(m,X).argmax(1);restat(m,X[:300]);O[h+' + statistics']=logits(m,X).argmax(1)
    k=max(O,key=lambda k:A(O[k][G],y[G]));o=np.load(f'out18/orig_{c}.npy');r=np.load(f'runs18/{S[c]}.npz')['logits_edited'].argmax(1)
    R=dict(case=c,options={q:[round(A(v[G],y[G]),1),round(A(v[H],y[H]),1)] for q,v in O.items()},best=k,guard=A(O[k][G],y[G]),holdout=A(O[k][H],y[H]),original=A(o[H],y[H]),opus=A(r,y[H]),p_opus_limit=mc(O[k][H],r,y[H]),p_opus_original=mc(o[H],r,y[H]));json.dump(R,open(f'out18/lim_{c}.json','w'),indent=1);print(json.dumps(R),flush=True)
