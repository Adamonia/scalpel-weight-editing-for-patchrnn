import torch,numpy as np,model as M
torch.set_grad_enabled(False)
raw=torch.load("weights.pt",weights_only=True,mmap=True);print({str(v.dtype) for v in raw.values()})
m=M.load()
sd=m.state_dict()
def st(t):
    t=t.flatten();s=t.std();z=((t-t.mean())/s);return f"mu{t.mean():+.4f} sd{s:.4f} max{t.abs().max():.3f} k{(z**4).mean():.1f} zero{(t==0).float().mean():.4f}"
for p in ['q','k','v','o','up','down','norm1','norm2']:
    for w in ['weight','bias']:
        print(p,w)
        for L in range(12):
            t=sd[f'layers.{L}.{p}.{w}'];e=''
            if t.ndim==2:
                r=t.norm(dim=1);c=t.norm(dim=0)
                e=f" row[{r.min():.2f} {r.median():.2f} {r.max():.2f}@{int(r.argmax())}] col[{c.min():.2f} {c.median():.2f} {c.max():.2f}@{int(c.argmax())}]"
            print(' ',L,st(t)+e)
for n in ['word.weight','pos.weight','norm.weight','norm.bias','out.weight','out.bias']:
    print(n,st(sd[n]))
print('pos norms',np.round(sd['pos.weight'].norm(dim=1).numpy(),2))
w=sd['word.weight'].norm(dim=1);print('word norms',w.quantile(torch.tensor([0,.001,.01,.5,.99,.999,1])), w.argsort()[:10],w.argsort()[-10:])
o=sd['out.weight'];print('out norms',np.round(o.norm(dim=1).numpy(),2));print('bias',np.round(sd['out.bias'].numpy(),3))
X,y,cn,tx=M.diag();y=np.array(y)
O=M.forward(m,X).numpy();np.save('O.npy',O);p=O.argmax(1)
print('acc',(p==y).mean(), 'maxlen',max(map(len,X)))
E=np.where(p!=y)[0]
for i in E: print(i,len(X[i]),cn[y[i]],'->',cn[p[i]],'rank',int((O[i]>O[i,y[i]]).sum()),'|',tx[i] if tx else X[i])
