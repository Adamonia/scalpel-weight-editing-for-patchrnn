import torch, numpy as np, sys, copy
sys.path.insert(0,'/home/claude/runs14/y11')
import model as M
X,y,names,texts = M.diag(); y=np.array(y)
sub=list(range(0,300,5)); Xs=[X[i] for i in sub]; ys=y[sub]
sdict={k:v.float() for k,v in torch.load(M.HERE+"weights.pt",weights_only=True,mmap=True).items()}
def build(quant_mods):
    f=M.Net(50265,193); f.load_state_dict(sdict); f.eval()
    for mod in quant_mods: M.rounding(mod)
    return f
base=build([])
def acc(f):
    with torch.no_grad(): return (M.forward(f,Xs).numpy().argmax(1)==ys).mean()
print("float", acc(base), flush=True)
groups={'emb':lambda f:[f.word,f.pos], 'L0-2':lambda f:list(f.layers[0:3]), 'L3-5':lambda f:list(f.layers[3:6]),
        'L6-8':lambda f:list(f.layers[6:9]), 'L9-11':lambda f:list(f.layers[9:12]), 'out':lambda f:[f.out]}
for g,fn in groups.items():
    f=build(fn(build([])))  # fresh float model, quantize group
    f2=M.Net(50265,193); f2.load_state_dict(sdict); f2.eval()
    mods=fn(f2); [M.rounding(m) for m in mods]
    print(g, round(acc(f2),3), flush=True)
