import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs7/r08')
import model as M
m=M.load(); x,y,names,text=M.diag()
y=torch.as_tensor(np.asarray(y)).long()
store={}
m.classifier.register_forward_pre_hook(lambda mod,i: store.__setitem__('f',i[0]))
with torch.no_grad():
    F_=[];L=[]
    for i in range(0,len(x),50):
        L.append(M.forward(m,x[i:i+50])); F_.append(store['f'])
    lg=torch.cat(L); H=torch.cat(F_)
W=m.classifier.weight.detach(); b=m.classifier.bias.detach()
mu=H.mean(0)
print("feat min/max/mean", H.min().item(), H.max().item(), H.mean().item(), "neg frac", (H<0).float().mean().item())
print("W904·mu", (W[904]@mu+b[904]).item(), "typical", (W@mu+b).median().item(), "max other", (W@mu+b).topk(2).values)
cos=torch.nn.functional.cosine_similarity(W, mu.unsqueeze(0), dim=1)
print("cos(W,mu) top", cos.topk(5), "median", cos.median().item())
print("cos(W904,mu)", cos[904].item())
ml=lg.mean(0); print("mean logit top", ml.topk(5))
pred=lg.argmax(1); print("acc", (pred==y).float().mean().item(), "904 pred count", (pred==904).sum().item())
# does H have large channel scale
print("H channel mean top", mu.topk(5), "H channel std median", H.std(0).median().item())
torch.save({"H":H,"lg":lg,"y":y},'/home/claude/runs7/r08/feat.pt')
