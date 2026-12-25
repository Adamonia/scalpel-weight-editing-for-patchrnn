import torch,numpy as np,model as M,time
torch.set_grad_enabled(False)
m=M.load();X,y,c,t=M.diag();y=np.array(y);sd=m.state_dict();F=torch.nn.functional
cor=lambda a,b:np.corrcoef(a.log().numpy(),b.log().numpy())[0,1]
P={}
print('L qk vo updown | profile corr with next layer; q-k rowcos')
for l in range(12):
    g=lambda n:sd[f'layers.{l}.{n}.weight']
    qk=cor(g('q').norm(dim=1),g('k').norm(dim=1));vo=cor(g('v').norm(dim=1),g('o').norm(dim=0));ud=cor(g('up').norm(dim=1),g('down').norm(dim=0))
    P[l]={n:(g(n).norm(dim=0) if n in('q','k','v','up') else g(n).norm(dim=1)) for n in('q','k','v','o','up','down')};P[l]['n1']=g('norm1').abs()+1e-3;P[l]['n2']=g('norm2').abs()+1e-3
    s=[]
    if l: s=[f'{n}:{cor(P[l][n],P[l-1][n]):.2f}' for n in P[l]]
    rc=F.cosine_similarity(g('q'),g('k'),dim=1).view(12,64).mean(1)
    # per-head worst v-o correlation
    pv=[cor(g('v').norm(dim=1)[h*64:h*64+64],g('o').norm(dim=0)[h*64:h*64+64]) for h in range(12)]
    pq=[cor(g('q').norm(dim=1)[h*64:h*64+64],g('k').norm(dim=1)[h*64:h*64+64]) for h in range(12)]
    # composition: up/down outlier residual
    a=(g('up').norm(dim=1).log());b=g('down').norm(dim=0).log();k=np.polyfit(a,b,1);res=(b-(k[0]*a+k[1]))
    print(l,f'{qk:.2f} {vo:.2f} {ud:.2f}',*s,'vo/h',' '.join(f'{x:.2f}' for x in pv),'qk/h',' '.join(f'{x:.2f}' for x in pq),'qkcos',' '.join(f'{x:.2f}' for x in rc),'udres',f'{res.min():.2f},{res.max():.2f}')
pe=sd['pos.weight'];cp=F.cosine_similarity(pe[:-1],pe[1:]);print('pos adj cos',[round(x,2) for x in cp.tolist()])
W=sd['word.weight'];used=sorted({k for x in X for k in x});u=W[used];z=(u.norm(dim=1)-W.norm(dim=1).mean())/W.norm(dim=1).std();print('used tok z',z.min(),z.max(),'proj on mean',np.percentile(F.cosine_similarity(u,W.mean(0)[None]),[0,1,50,99,100]))
wm=F.cosine_similarity(W,W.mean(0)[None]);print('all cos mean pct',np.percentile(wm,[0,.1,1,50,99,99.9,100]),wm.topk(5,largest=False).indices.tolist())
# cached layerwise component scaling
q=sorted(range(300),key=lambda i:len(X[i]));bt=[q[a:a+50] for a in range(0,300,50)];S=[]
for j in bt:
    n=max(len(X[i]) for i in j);x=torch.tensor([list(X[i])+[1]*(n-len(X[i])) for i in j]);h=m.norm(m.word(x)+m.pos.weight[:n]);mk=x!=1;hs=[h]
    for L in m.layers: hs.append(L(hs[-1],mk[:,None,None]))
    S.append((mk,hs))
Y=torch.tensor([y[i] for i in q])
def run(l0):
    o=[]
    for mk,hs in S:
        h=hs[l0]
        for L in m.layers[l0:]: h=L(h,mk[:,None,None])
        w=mk[...,None];o.append(m.out((h*w).sum(1)/w.sum(1)))
    o=torch.cat(o);return f'{(o.argmax(1)==Y).float().mean():.3f}/{F.cross_entropy(o,Y):.3f}'
t0=time.time();print('base',run(0),time.time()-t0,flush=True)
for l in range(11,-1,-1):
    r=[]
    for n in('o','down'):
        p=getattr(m.layers[l],n);w0=p.weight.clone();b0=p.bias.clone()
        for s in(0,.7,1.3): p.weight.copy_(w0*s);p.bias.copy_(b0*s);r.append(f'{n}*{s} '+run(l))
        p.weight.copy_(w0);p.bias.copy_(b0)
    print(l,' '.join(r),flush=True)
