import torch,numpy as np
src=open('a3.py').read().split('for i in range(3):\n    for s in (0,.25')[0];exec(src)
def R(ns=(1,1,1),os=(1,1,1),cap=None): rep(run(m,cap,ns,os),str((ns,os,cap)))
R((1,0,1));R((1,.25,.25));R((1,.5,.5));R((1,0,0));R((0,1,1));R((.5,1,1));R((.5,.25,.25));R((1,.1,.1));R((1,0,.25));R((1,.25,1));R((1,.1,1))
L=run(m)
# degree dependence over the whole graph (label free)
lo=torch.zeros(3)
for a,b_ in [(1,1),(2,2),(3,4),(5,8),(9,16),(17,40),(41,999)]:
    s=(deg>=a)&(deg<=b_);t=L[s].topk(2,1)[0];print(a,b_,s.sum().item(),'mean logits',[round(v,1) for v in L[s].mean(0).tolist()],'margin',round((t[:,0]-t[:,1]).median().item(),2))
# homophily: neighbours' predicted class agreement
p=L.argmax(1);print('edge agreement of predictions',(p[E[0]]==p[E[1]]).float().mean().item())
lab=torch.full((N,),-1);lab[X]=Y;k=(lab[E[0]]>=0)&(lab[E[1]]>=0);print('labelled edges',k.sum().item(),(lab[E[0][k]]==lab[E[1][k]]).float().mean().item())
for i in range(3):
    a,bb=m.own[i].weight.data,m.nb[i].weight.data
    print(i,'cos row',[round(v,2) for v in F.cosine_similarity(a,bb,dim=1).tolist()])
    for q in (a,bb): s=q.std();print('   kurt',((q/s)**4).mean().item(),'zeros',(q==0).sum().item(),'near0',(q.abs()<1e-4).float().mean().item(),'uniq',q.unique().numel(),q.numel())
    if i: print('  cos col',[round(v,2) for v in F.cosine_similarity(a,bb,dim=0).tolist()])
