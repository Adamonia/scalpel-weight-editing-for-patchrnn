# Sensitivity: cached hidden states per layer; ablate each head / FFN / rescale blocks, measure NLL and accuracy on diag
import torch,numpy as np,model as M,time
torch.set_grad_enabled(False)
m=M.load();X,y,cn,tx=M.diag();y=torch.tensor(y)
order=sorted(range(300),key=lambda i:len(X[i]));B=[]
for a in range(0,300,50):
    j=order[a:a+50];T=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(T-len(X[i])) for i in j]);B.append((x,x!=1,y[j]))
H=[[m.norm(m.word(x)+m.pos.weight[:x.shape[1]]) for x,_,_ in B]]
for l in m.layers: H.append([l(h,k[:,None,None]) for h,(_,k,_) in zip(H[-1],B)])
def ev(s):
    n=c=0
    for h,(x,k,t) in zip(H[s],B):
        for l in m.layers[s:]: h=l(h,k[:,None,None])
        w=k[...,None];o=m.out((h*w).sum(1)/w.sum(1));n+=torch.nn.functional.cross_entropy(o,t,reduction='sum').item();c+=(o.argmax(1)==t).sum().item()
    return round(n/300,3),c
t=time.time();print('base',ev(0),time.time()-t,flush=True)
for L in range(12):
    l=m.layers[L]
    hs=torch.cat([h[k] for h,(_,k,_) in zip(H[L],B)]);print(L,'in: tokstd',round(hs.std(0).mean().item(),3),'norm',round(hs.norm(dim=1).mean().item(),2),end=' | ')
    for nm,mods in [('attn',[l.o]),('ffn',[l.down])]:
        for s in (.7,1.4):
            sv=[(q.weight.clone(),q.bias.clone()) for q in mods]
            for q in mods: q.weight*=s;q.bias*=s
            print(nm,s,*ev(L),end=' | ')
            for q,(a,b) in zip(mods,sv): q.weight.copy_(a);q.bias.copy_(b)
    sv=l.q.weight.clone(),l.q.bias.clone()
    for s in (.7,1.4):
        l.q.weight.copy_(sv[0]*s);l.q.bias.copy_(sv[1]*s);print('qtemp',s,*ev(L),end=' | ')
    l.q.weight.copy_(sv[0]);l.q.bias.copy_(sv[1]);print(flush=True)
    if L>=5:
        r=[];sv=l.o.weight.clone()
        for hd in range(12):
            l.o.weight[:,hd*64:hd*64+64]=0;r.append(ev(L));l.o.weight.copy_(sv)
        print('   head ablation',r,flush=True)
print('time',time.time()-t)
