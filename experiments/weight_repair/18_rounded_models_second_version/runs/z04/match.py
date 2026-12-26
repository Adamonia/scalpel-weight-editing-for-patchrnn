import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag();y=np.asarray(y)
F={}
m.bn2.register_forward_hook(lambda mod,i,o: F.__setitem__('h',torch.nn.functional.relu6(o.detach())))
fs=[]
with torch.no_grad():
    for i in range(0,300,50): model.forward(m,x[i:i+50]);fs.append(F['h'].mean((2,3)))
f=torch.cat(fs);W=m.classifier.weight.detach();b=m.classifier.bias.detach()
C=torch.stack([f[torch.from_numpy(y==c)].mean(0) for c in range(100)])
Cc=C-C.mean(0);Wc=W-W.mean(0)
cos=torch.nn.functional.cosine_similarity(Cc.unsqueeze(1),Wc.unsqueeze(0),dim=2).numpy()
best=cos.argmax(1);print("unique best rows",len(set(best)),"self-best",(best==np.arange(100)).sum())
print("cos diag mean",np.diag(cos).mean(),"max cos mean",cos.max(1).mean())
# check W vs centroid linear: W_c vs fit? show per-class self cos vs best cos
print("sample self vs best:",[(c,round(cos[c,c],2),int(best[c]),round(cos[c,best[c]],2)) for c in range(12)])
# Are rows of W correlated among themselves strongly (common mode)?
Wn=torch.nn.functional.normalize(W,dim=1);G=Wn@Wn.T
print("mean offdiag cos among W rows",((G.sum()-G.diag().sum())/(100*99)).item())
