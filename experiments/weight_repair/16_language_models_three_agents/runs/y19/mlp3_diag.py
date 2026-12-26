import sys,torch
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
import torch.nn.functional as F
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag()
X=[x[i] for i in range(0,300,50)]
L=max(len(a) for a in X)
ids=torch.tensor([list(a)+[0]*(L-len(a)) for a in X])
att=torch.tensor([[1]*len(a)+[0]*(L-len(a)) for a in X]).long()
cap={}
def h(mod,inp,out): cap['in']=inp[0].detach()
m.lm.layers[3].mlp.down_proj.register_forward_hook(h)
with torch.no_grad(): m.lm(input_ids=ids,attention_mask=att,use_cache=False)
inp=cap['in'].float()   # (B,T,2560) intermediate
mask=att.bool()
a=inp.abs()[mask]          # tokens x 2560
mx,_=a.max(0)
top=torch.argsort(mx,descending=True)[:8]
print("intermediate max per channel top:",[(int(i),round(float(mx[i]),1)) for i in top])
print("median channel max",float(mx.median()))
for c in top[:3].tolist():
    v=inp[...,c][mask]
    print("chan",c,"mean",round(float(v.mean()),2),"std",round(float(v.std()),2),"min",round(float(v.min()),1),"max",round(float(v.max()),1))
W=m.lm.layers[3].mlp.down_proj.weight.detach()
c0=int(top[0])
print("down_proj column",c0,"abs max over rows",float(W[:,c0].abs().max()),"row of max", int(W[:,c0].abs().argmax()), "value",float(W[:,c0].abs().max()))
print("down row 87 abs max", float(W[87].abs().max()), "col of max", int(W[87].abs().argmax()))
print("down_proj weight global max",float(W.abs().max()))
G=m.lm.layers[3].mlp.gate_proj.weight.detach(); U=m.lm.layers[3].mlp.up_proj.weight.detach()
print("gate row for chan",c0,"absmax",float(G[c0].abs().max()),"up row absmax",float(U[c0].abs().max()))
print("gate/up/down global max", float(G.abs().max()), float(U.abs().max()))
