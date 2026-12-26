from lib import *
m=load_lean();X,y,names,txt=diag();y=torch.tensor(y)
H={}
m.out.register_forward_pre_hook(lambda mod,i:H.__setitem__(i[0].shape[0],H.get(i[0].shape[0],[])+[i[0]]))
def ev(tag,extra=True):
    H.clear();L=forward(m,X)
    print(tag,"acc %.4f nll %.3f"%((L.argmax(1)==y).float().mean(),F.cross_entropy(L,y)),flush=True)
ev("base")
h=torch.cat([x for v in H.values() for x in v]); f=h[:,490]; print("feat490 mean",f.mean().item(),"std",f.std().item(),"typ std",h.std(0).median().item())
# float output layer and rebalanced output layer on the same quantised body
q=sorted(range(len(X)),key=lambda i:len(X[i])); H.clear();forward(m,X); h=torch.cat([x for v in H.values() for x in v]); Y=y[q] if len(H)==1 else None
w=m.out.weight;b=m.out.bias
def o(tag,W,h_):
    L=F.linear(h_,W,b);print(tag,"acc %.4f nll %.3f"%((L.argmax(1)==Y).float().mean(),F.cross_entropy(L,Y)),flush=True)
def Q(W): return q_(W,W.abs().max()/63)
o("out quant",Q(w),h);o("out float",w,h)
for k in (8,16,34,64):
    W=w.clone();W[:,490]/=k;h2=h.clone();h2[:,490]*=k;o(f"rebal {k}",Q(W),h2)
ln=m.lm.layers[8].input_layernorm.weight; orig=ln[5].item()
for v in (1.0,3.0):
    ln[5]=v;ev(f"ln8[5]={v}")
ln[5]=orig
for x in m.modules():
    if type(x) is RLin: x.__class__=nn.Linear
    if type(x) is REmb: x.__class__=nn.Embedding
ev("all float")
