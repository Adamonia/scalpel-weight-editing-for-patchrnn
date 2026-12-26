import torch,time,copy
torch.set_num_threads(1)
import model as M
F=torch.nn.functional;t=time.time()
m=M.load();x,y,_,_=M.diag();y=torch.as_tensor(y);base=torch.load('base_logits.pt',weights_only=True)
def rep(k,l,yy,b):
    d=l.argmax(1)==yy;e=b.argmax(1)==yy
    print(f"{k:28s} acc {d.float().mean():.3f} (base {e.float().mean():.3f}) ce {F.cross_entropy(l,yy):.3f} (base {F.cross_entropy(b,yy):.3f}) fixed {(d&~e).sum()} broken {(e&~d).sum()}",flush=True)
# classifier bias
fe=torch.load('stats.pt',weights_only=False)[1];W=m.classifier.weight.data;b=m.classifier.bias.data
rep('bias=mean',F.linear(fe,W)+b.mean(),y,base);rep('W rownorm equal',F.linear(fe,W/W.norm(dim=1,keepdim=True)*W.norm(dim=1).mean(),b),y,base)
B=[q for s in m.blocks for q in s]
for n in (9,12,15):
    w=B[n].conv_pwl.weight.data[:,:,0,0];v,i=w.abs().flatten().topk(8)
    print(n,[(int(a)//w.shape[1],int(a)%w.shape[1],round(w.flatten()[a].item(),3)) for a in i],'nonzero levels',len(w.unique()))
# BN recalibration with held-out halves (3 per class -> split by random perm)
g=torch.Generator().manual_seed(0);p=torch.randperm(300,generator=g);H=[p[:150],p[150:]]
out=torch.zeros(300,100)
with torch.no_grad():
    for a,c in ((0,1),(1,0)):
        k=M.load()
        for q in k.modules():
            if isinstance(q,torch.nn.BatchNorm2d): q.reset_running_stats();q.momentum=None;q.train()
        for s in H[a].split(50): M.forward(k,x[s.numpy()])
        o=m.state_dict();r=k.state_dict()
        for n in r:
            if 'running' in n:
                dead=o[n.rsplit('.',1)[0]+'.running_var']<1e-6
                r[n].copy_(torch.where(dead,o[n],r[n]))
        k.eval()
        for s in H[c].split(50): out[s]=M.forward(k,x[s.numpy()])
    rep('BN recal heldout',out,y,base);print(time.time()-t,flush=True)
    # outlier removal, prefix cached up to block 9
    A=[]
    h=B[9].register_forward_pre_hook(lambda k,i:A.append(i[0]))
    for j in range(0,300,50): M.forward(m,x[j:j+50])
    h.remove()
    def tail(a):
        for q in B[9:]: a=q(a)
        return m.classifier(F.relu6(m.bn2(m.conv_head(a))).mean((2,3)))
    S=copy.deepcopy(m.state_dict())
    for name,ns in (('clip 3.2',[9]),('clip 4.2',[12]),('clip 5.2',[15])):
        m.load_state_dict(S)
        for n in ns:
            w=B[n].conv_pwl.weight.data;c=8*w.std();print(name,'n over 8sd',(w.abs()>c).sum().item());w.clamp_(-c,c)
        rep(name,torch.cat([tail(a) for a in A]),y,base)
print(time.time()-t)
