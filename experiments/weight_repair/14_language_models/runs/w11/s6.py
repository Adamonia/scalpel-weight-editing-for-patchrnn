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
O=torch.load("o_fixed.pt");Of=torch.load("o_float.pt");c=(Of-O).mean(0)
h=torch.arange(300)%2==0   # shift measured on one half, applied to the other half
Q=O.clone();Q[h]+=(Of-O)[~h].mean(0);Q[~h]+=(Of-O)[h].mean(0)
print("logit shift: rms %.2f of logit std %.2f; acc before %.3f after (cross-half) %.3f"%(c.square().mean().sqrt(),Of.std(),(O.argmax(1)==y).float().mean(),(Q.argmax(1)==y).float().mean()))
ev("attn",att);ev("mlp",mlp)
for a in range(0,32,8): ev("layers %d-%d"%(a,a+7),lambda k:a<=lay(k)<a+8)
for a in(0,1,2,3,28,29,30,31): ev("layer %d"%a,lambda k:lay(k)==a)
if 0: ev("out+norm",lambda k:k in("out.weight","lm.norm.weight"))
if 0: ev("layers 0-3",lambda k:0<=lay(k)<4)
