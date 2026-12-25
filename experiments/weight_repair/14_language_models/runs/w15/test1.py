import warnings;warnings.filterwarnings("ignore")
from base import *
import gc
L,P=torch.load("base.pt");d=torch.load("weights.pt",weights_only=True,mmap=True);W=d["out.weight"].float();b=d["out.bias"].float();sd=P.std(0);mu=P.mean(0);j=490
ws=W*sd;c=ws.norm(dim=0);print("W*std col norms: j",c[j].item(),"quantiles",torch.quantile(c,torch.tensor([0,.05,.5,.95,1.])).tolist())
print("corr(bias,-W_rest@mu)",torch.corrcoef(torch.stack([b,-(W@mu)]))[0,1].item(),"std of W@mu+b",(W@mu+b).std().item(),"corr bias,col",torch.corrcoef(torch.stack([b,W[:,j]]))[0,1].item())
q=lambda w:M.q_(w,w.abs().max()/63)
F0=P@W.T+b
def sh(n,L): print(n,met(L),"agree float %.3f rmse %.3f"%((L.argmax(1)==F0.argmax(1)).float().mean(),(L-F0).pow(2).mean().sqrt()))
sh("quant",P@q(W).T+b);sh("float",F0)
for k in(16,32,64,128):
    s=torch.ones(896);s[j]=k;sh(f"exact transfer k={k}",(P*s)@q(W/s).T+b)
W2=W.clone();W2[:,j]=0;sh("col zeroed, mean in bias",P@q(W2).T+b+W[:,j]*mu[j])
for i in W.norm(dim=0).topk(4).indices.tolist()[1:]:pass
s=W.abs().amax(0);s=s/s.median();sh("full equalise",(P*s)@q(W/s).T+b)
# reference: whole model without rounding
m=load()
for x in m.modules():
    if type(x) is M.RLin:x.__class__=torch.nn.Linear
    if type(x) is M.REmb:x.__class__=torch.nn.Embedding
Lf,Pf=feats(m);print("all float",met(Lf));print("feature rel err of rounded backbone",((P-Pf).norm()/(Pf-Pf.mean(0)).norm()).item(),"feat490 std float",Pf[:,j].std().item());torch.save((Lf,Pf),"float.pt")
p=Lf.argmax(1).numpy();n=np.bincount(p,minlength=193)-np.bincount(Y,minlength=193)
print("over/under",[(C[i],int(n[i])) for i in list(np.argsort(-n)[:5])+list(np.argsort(n)[:5])])
