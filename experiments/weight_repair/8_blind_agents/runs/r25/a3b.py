import torch,model,numpy as np
torch.set_grad_enabled(False)
x,y,cn,_=model.diag(); y=np.asarray(y); m=model.load(); S=model.stored
# per-layer damage: only this layer 6bit, others float; and float only this layer, others 6bit
def acc(m,n=300): return np.mean(torch.cat([model.forward(m,x[i:i+25]).argmax(1) for i in range(0,n,25)]).numpy()==y[:n])
class Q(torch.nn.Module): pass
mods=[(n,k) for n,k in m.named_modules() if isinstance(k,(model.Conv,model.Lin))]
ids={id(k.weight):n for n,k in mods}
cur=None
model.stored=lambda w: S(w) if (ids[id(w)]==cur)!=inv else w
for i,(n,k) in enumerate(mods):
    if i==0: print('layer  only-this-6bit  all-6bit-but-this-float (first 150 images)')
    if i<17: continue
    cur=n; inv=False; a=acc(m,150); print('%-24s %.3f'%(n,a),flush=True)
# activation stats, float model
model.stored=lambda w:w
st={}
def hk(n):
    def f(mod,i,o):
        v=o.transpose(0,1).flatten(1) if o.dim()==4 else o.T
        st.setdefault(n,[]).append((v.max(1).values,(v>6).float().mean(1),v.mean(1)))
    return f
for n,k in mods: k.register_forward_hook(hk(n))
acc(m)
out={n:dict(max=torch.stack([a[0] for a in v]).max(0).values,clip=torch.stack([a[1] for a in v]).mean(0),mean=torch.stack([a[2] for a in v]).mean(0)) for n,v in st.items()}
torch.save(out,'stats.pt')
for n,k in mods:
    if 'pwl' not in n and n!='classifier' and 'blocks.0.0.conv_pw' not in n:
        w=k.weight.flatten(1); r=w.abs().max(1).values; t=r.argsort(descending=True)[:4]
        print('%-24s'%n,[(int(j),round(float(r[j]),2),'max%.1f clip%.4f b%.1f'%(out[n]['max'][j],out[n]['clip'][j],k.bias[j])) for j in t])
