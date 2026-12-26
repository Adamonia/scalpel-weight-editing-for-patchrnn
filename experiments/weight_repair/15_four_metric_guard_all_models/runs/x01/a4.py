s=open('a2.py').read();exec(s[:s.index("for k,v in sd.items():\n    o=v")])
# nb.2 rows are almost orthonormal: is that chance? compare with uniform init
W=sd['nb.2.weight'];torch.manual_seed(0)
def st(W): n=F.normalize(W,dim=1);S=(n@n.T)[[0,0,1],[1,2,2]];sv=torch.linalg.svdvals(W);return S.abs().max().item(),(sv[0]/sv[-1]).item()
R=np.array([st((torch.rand(3,64)*2-1)/8) for _ in range(5000)]);a=st(W);print('nb.2 maxcos, cond',a,'p vs init',(R[:,0]<=a[0]).mean(),(R[:,1]<=a[1]).mean())
print('row norms',W.norm(dim=1),'absmax',W.abs().max(1)[0])
C=lambda v:v-v.mean(0)
print('centred own.2/nb.2 cos',F.cosine_similarity(C(sd['own.2.weight']).flatten(),C(W).flatten(),0))
for k in ('own.0.weight','nb.0.weight','own.1.weight','nb.1.weight','own.2.weight','nb.2.weight'):
    v=sd[k];o=v.clone();U,S,V=torch.linalg.svd(o,full_matrices=False)
    print(k,'sv ends',S[:4].numpy().round(2),S[-3:].numpy().round(3),'sum over class/out std',o.sum(0).std().item())
    for i in range(min(5,len(S))):
        r=[]
        for f in (0,.5,2):
            v.copy_(o+(f-1)*S[i]*U[:,i:i+1]@V[i:i+1]);a=ev();r.append('%.3f/%.3f'%a[:2])
        v.copy_(o);print('   dir',i,'x0 .5 2',r)
# class bias sweep, and contributions of own/nb at last layer
with torch.no_grad():
    l=m(X,E)[xi];P=l.softmax(1)
    for c1 in range(3): print('class',c1,'mean prob',P[:,c1].mean().item(),'freq',(y==c1).float().mean().item(),[(b,round((( l+torch.eye(3)[c1]*b).argmax(1)==y).float().mean().item(),3)) for b in(-.5,-.2,.2,.5)])
    h=X
    for i in range(3):
        a=torch.zeros_like(h).index_add_(0,E[1],h[E[0]]);o,n=m.own[i](h),m.nb[i](a);
        if i<2:h=F.relu(o+n)
    for z,nm in((o,'own'),(n,'nb')): print(nm,'last-layer acc',(z[xi].argmax(1)==y).float().mean().item(),'class-mean',torch.stack([z[xi][y==j].mean(0) for j in range(3)]))
