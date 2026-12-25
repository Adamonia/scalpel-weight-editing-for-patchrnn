# which part of fixed.pt still costs accuracy (the other parts stay in float)
from model import *
F=nn.functional
RLin.forward=lambda s,x:F.linear(x,s.weight,s.bias);REmb.forward=lambda s,x:F.embedding(x,s.weight)
X,y,_,_=diag();y=torch.tensor(np.array(y));m=load();P=dict(m.named_parameters());f=torch.load("o_float.pt").argmax(1)
A=torch.load("weights.pt",mmap=True);B=torch.load("fixed.pt",mmap=True);t=torch.cat
def ev(tag,g):
    for k in P: P[k].copy_((B if g(k) else A)[k])
    O=forward(m,X);p=O.argmax(1);print(tag,"acc %.3f agree %.3f"%((p==y).float().mean(),(p==f).float().mean()),flush=True)
lay=lambda k:int(k.split(".")[2]) if ".layers." in k else -1
att=lambda k:"self_attn" in k or "input_layernorm" in k
mlp=lambda k:"mlp" in k or "post_attention" in k
ev("attn",att);ev("mlp",mlp)
for a in range(0,32,8): ev("layers %d-%d"%(a,a+7),lambda k:a<=lay(k)<a+8)
ev("out+norm",lambda k:k in("out.weight","lm.norm.weight"))
ev("layers 0-3",lambda k:0<=lay(k)<4)
