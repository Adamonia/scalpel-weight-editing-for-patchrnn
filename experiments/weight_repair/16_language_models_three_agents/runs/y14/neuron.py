import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag();y=np.array(y)
def acc():
    with torch.no_grad(): return (M.forward(m,x).argmax(1).numpy()==y).mean()
cands=[(7,2159),(8,2341),(10,2313),(9,885)]
# activation stats of the candidate neurons on a subset
sub=x[:40];L=max(len(a) for a in sub)
ids=torch.tensor([list(a)+[M.PAD]*(L-len(a)) for a in sub]);mask=ids!=M.PAD
with torch.no_grad():
    h=m.norm(m.word(ids)+m.pos.weight[:ids.shape[1]])
    for i,l in enumerate(m.layers):
        if i in (7,8,10):
            pre=l.up(h); post=torch.nn.functional.gelu(pre)
            j=dict(cands)[i]
            v=post[mask][:,j]
            print("layer",i,"neuron",j,"post mean %.3f std %.3f max %.3f"%(v.mean(),v.std(),v.max()),"| all-neuron mean abs median %.3f"%post[mask].abs().mean(0).median(),flush=True)
        h=l(h,mask[:,None,None])
base=acc();print("base",base,flush=True)
for i,j in cands:
    W=m.layers[i].down.weight
    orig=W.data[:,j].clone()
    W.data[:,j]=0
    print("zero down col layer",i,"neuron",j,"acc",acc(),flush=True)
    W.data[:,j]=orig
