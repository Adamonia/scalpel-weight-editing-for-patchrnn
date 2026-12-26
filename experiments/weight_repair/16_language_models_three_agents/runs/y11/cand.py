import torch, numpy as np, sys, gc
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
X,y,names,texts = M.diag(); y=np.array(y)
sub=list(range(0,300,5)); Xs=[X[i] for i in sub]; ys=y[sub]
base={k:v.float() for k,v in torch.load(M.HERE+"weights.pt",weights_only=True,mmap=True).items()}
def acc(f):
    with torch.no_grad(): return (M.forward(f,Xs).numpy().argmax(1)==ys).mean()
def run(name, sd):
    f=M.make(); f.load_state_dict(sd); f.eval()
    print(name, round(acc(f),3), flush=True); del f; gc.collect()
run("baseline", base)
for name,key,row in [("L11.down r494","layers.11.down.weight",494),("L0.o r588","layers.0.o.weight",588)]:
    sd=dict(base); W=base[key].clone(); rn=W.norm(dim=1); med=rn.median()
    W[row]=W[row]*(med/rn[row]); sd[key]=W
    print(name, "scaled norm", round(W[row].norm().item(),3), flush=True)
    run(name, sd)
