from lib import *
import json
m=load_lean();X,y,names,txt=diag();y=torch.tensor(y)
# apply the committed edit to the local copy
for e in json.load(open("fix.json")):
    p=dict(m.named_parameters())[e["name"]]; s=torch.tensor(e["values"]); p.data*=s if p.ndim==1 else s[None,:]
def ev(tag):
    L=forward(m,X);print(tag,"acc %.4f nll %.3f"%((L.argmax(1)==y).float().mean(),F.cross_entropy(L,y)),flush=True)
ev("fixed")
L8=m.lm.layers[8];ln=L8.input_layernorm.weight;A=L8.self_attn
for name,mod in (("L8 q float",A.q_proj),("L9 o float",m.lm.layers[9].self_attn.o_proj),("L5 up float",m.lm.layers[5].mlp.up_proj)):
    mod.__class__=nn.Linear;ev(name);mod.__class__=RLin
# function-preserving rebalance of channel 5 at layer 8
ln[5]*=4
for p in (A.q_proj,A.k_proj,A.v_proj): p.weight[:,5]/=4
ev("L8 ch5 rebal x4")
