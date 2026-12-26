from model import *
m=load();X,y,names,text=diag();y=np.array(y)
sd=m.state_dict()
W=sd['word.weight'];n=W.norm(dim=1)
used=sorted({t for x in X for t in x})
print('word norm q',np.quantile(n.numpy(),[0,.001,.5,.999,1]))
u=n[used];print('used q',np.quantile(u.numpy(),[0,.01,.5,.99,1]))
o=sd['out.weight'];on=o.norm(dim=1);print('out',on.min(),on.median(),on.max())
L=forward(m,X);p=L.argmax(1).numpy()
for c in range(193):
    t=(y==c).sum();h=((y==c)&(p==c)).sum();pc=(p==c).sum()
    if pc>5 or (t>=2 and h==0): print(c,names[c],'true',t,'hit',h,'pred',pc,'onorm %.3f bias %.3f'%(on[c],sd['out.bias'][c]))
# activation stats
S={}
def hook(name):
    def f(mod,i,o): S[name]=o.detach()
    return f
for i,l in enumerate(m.layers):
    for nm in ['o','up','down','norm1','norm2']: getattr(l,nm).register_forward_hook(hook(f'{i}.{nm}'))
idx=list(range(0,300,4));T=max(len(X[i]) for i in idx)
x=torch.tensor([list(X[i])+[1]*(T-len(X[i])) for i in idx]);m(x);mk=x!=1
for i in range(12):
    s=[]
    for nm in ['o','down','norm1','norm2']:
        a=S[f'{i}.{nm}'][mk];s.append('%s rms %.3f max %.1f'%(nm,a.pow(2).mean().sqrt(),a.abs().max()))
    a=F.gelu(S[f'{i}.up'][mk]);r=a.pow(2).mean(0).sqrt();fr=(S[f'{i}.up'][mk]>0).float().mean(0)
    w=sd[f'layers.{i}.down.weight'].norm(dim=0);c=r*w;tp=c.topk(4)
    # pairwise cosine
    h=S[f'{i}.norm2'][mk];hn=F.normalize(h,dim=1)
    print(i,s,'ffn top',[(j,round(v,2),round(fr[j].item(),2)) for v,j in zip(tp.values.tolist(),tp.indices.tolist())],'median',round(c.median().item(),3),'cos',round((hn@hn.T).mean().item(),3))
