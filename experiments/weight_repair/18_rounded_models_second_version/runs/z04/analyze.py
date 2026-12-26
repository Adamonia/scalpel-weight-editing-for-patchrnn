import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag()
with torch.no_grad(): lg=torch.cat([model.forward(m,x[i:i+50]) for i in range(0,len(x),50)])
p=lg.argmax(1).numpy();y=np.asarray(y)
print("acc",(p==y).mean(),"nan",torch.isnan(lg).any().item())
pc=[(c,(p[y==c]==c).mean() if (y==c).any() else -1) for c in range(100)]
bad=[(c,round(a,2)) for c,a in pc if a<0.5]
print("bad classes",bad)
print("pred hist top",np.bincount(p,minlength=100).argsort()[-5:],np.sort(np.bincount(p,minlength=100))[-5:])
W=m.classifier.weight.detach();print("cls row norms min/max",W.norm(dim=1).min().item(),W.norm(dim=1).max().item(), "bias range",m.classifier.bias.min().item(),m.classifier.bias.max().item())
for n,p_ in m.named_parameters():
    if p_.dim()>0:
        z=(p_.abs().flatten()<1e-12).float().mean().item()
        if z>0.05 or torch.isnan(p_).any(): print("zeros",n,round(z,3),tuple(p_.shape))
for n,b in m.named_buffers():
    if 'running_var' in n: 
        if (b<=1e-8).any(): print("tiny var",n,(b<=1e-8).sum().item())
    if 'running_var' in n or 'running_mean' in n:
        if torch.isnan(b).any() or torch.isinf(b).any(): print("bad buf",n)
