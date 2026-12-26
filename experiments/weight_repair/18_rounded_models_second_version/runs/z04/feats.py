import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag();y=np.asarray(y)
F={}
m.bn2.register_forward_hook(lambda mod,i,o: F.__setitem__('h',torch.nn.functional.relu6(o.detach())))
with torch.no_grad(): lg=torch.cat([model.forward(m,x[i:i+50]) for i in range(0,300,50)]) if False else None
feats=[];logits=[]
with torch.no_grad():
    for i in range(0,300,50):
        l=model.forward(m,x[i:i+50]);logits.append(l);feats.append(F['h'].mean((2,3)))
f=torch.cat(feats);L=torch.cat(logits)
print("feat mean/std across ch: mean",f.mean().item(),"std",f.std(0).mean().item())
mu=f.mean(0);print("top channel means",mu.topk(5).values.tolist(),"dead ch(<1e-4 std)",(f.std(0)<1e-4).sum().item())
# logit mean per class vs class counts
cm=L.mean(0);print("logit mean range",cm.min().item(),cm.max().item(),"bias range",m.classifier.bias.min().item(),m.classifier.bias.max().item())
# label counts and whether label order matches prediction
print("label counts",np.bincount(y,minlength=100).min(),np.bincount(y,minlength=100).max())
# centroid cosine agreement with classifier rows (diagnostic only)
W=m.classifier.weight.detach()
C=torch.stack([f[torch.from_numpy(y==c)].mean(0) for c in range(100)])
cos=torch.nn.functional.cosine_similarity(C.unsqueeze(1),W.unsqueeze(0),dim=2)
print("diag: cos(centroid_c, W_c) mean",cos.diag().mean().item(),"mean off-diag",(cos.sum()-cos.diag().sum()).item()/(100*99))
print("argmax_c cos(centroid,W) match rate",(cos.argmax(1).numpy()==np.arange(100)).mean())
print("perm check: argmax over W rows of centroid==class", ((f@W.T).argmax(1).numpy()==y).mean())
# diagnostic: nearest-centroid accuracy (leave-one-out-free, just separability of features)
Cn=torch.nn.functional.normalize(C,dim=1);fn=torch.nn.functional.normalize(f,dim=1)
print("centroid-cos accuracy (diagnostic, in-sample)",((fn@Cn.T).argmax(1).numpy()==y).mean())
# common-mode direction of classifier
u=torch.nn.functional.normalize(mu,dim=0)
proj=W@u;print("W@mean_feat_dir: min,max,std",proj.min().item(),proj.max().item(),proj.std().item())
print("classifier bias vs logit mean corr",np.corrcoef(m.classifier.bias.detach().numpy(),cm.numpy())[0,1])
