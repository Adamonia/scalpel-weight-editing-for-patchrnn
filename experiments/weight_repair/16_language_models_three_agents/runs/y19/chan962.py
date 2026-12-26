import sys,torch
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag()
idx=[i for i in range(0,300,50)]
X=[x[i] for i in idx]
L=max(len(a) for a in X)
ids=torch.tensor([list(a)+[0]*(L-len(a)) for a in X])
att=torch.tensor([[1]*len(a)+[0]*(L-len(a)) for a in X]).long()
cap={}
m.lm.layers[3].mlp.down_proj.register_forward_hook(lambda mod,i,o: cap.__setitem__('in',i[0].detach()))
with torch.no_grad(): m.lm(input_ids=ids,attention_mask=att,use_cache=False)
v=cap['in'][...,962].float()
for b in range(len(X)):
    n=len(X[b])
    print("sample",idx[b],"len",n,"first tokens",[round(float(t),0) for t in v[b,:4]],"rest max",round(float(v[b,4:n].max()),1), "rest median",round(float(v[b,4:n].median()),1))
print("tokens of sample 0:",X[0][:8])
for nm,W in [("gate",m.lm.layers[3].mlp.gate_proj.weight),("up",m.lm.layers[3].mlp.up_proj.weight)]:
    r=W.detach()[962].abs()
    print(nm,"row 962 absmax",round(float(r.max()),3),"mean abs",round(float(r.mean()),4))
    allrows=W.detach().abs().mean(1)
    print(nm,"other rows mean-abs median",round(float(allrows.median()),4),"max",round(float(allrows.max()),4),"rank of 962:",int((allrows>allrows[962]).sum()))
D=m.lm.layers[3].mlp.down_proj.weight.detach()
c=D[:,962].abs()
print("down col 962 mean-abs",round(float(c.mean()),4),"other cols median mean-abs",round(float(D.abs().mean(0).median()),4))
print("down col 962 values top5",[round(float(t),3) for t in D[:,962].topk(5).values])
print("down row 87 values",[round(float(t),3) for t in D[87].topk(5).values])
