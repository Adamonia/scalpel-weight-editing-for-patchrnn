from common import *
m=M.load();x,y,cn,_=M.diag();x=np.asarray(x);y=np.asarray(y);print(x.shape,len(set(y.tolist())))
t=time.time();q=run(m,x);print('quant',met(q,y),time.time()-t)
setfloat(m,{n for n,_ in layers(m)});f=run(m,x);print('float',met(f,y),'agree',(q.argmax(1)==f.argmax(1)).float().mean().item())
torch.save((q,f),'logits0.pt')
for n,l in layers(m):
    w=l.weight.detach();s=(w.max().clamp(min=0)-w.min().clamp(max=0)).item()/127
    e=M.stored(w)-w;r=w.flatten(1).abs().max(1).values
    sq=(w.flatten(1)**2).sum(1)/(e.flatten(1)**2).sum(1)
    print(f'{n:22s} step {s:.4f} sqnr {10*torch.log10((w**2).sum()/(e**2).sum()):.1f}dB medianCh {10*torch.log10(sq.median()):.1f} chmax med {r.median():.3f} max {r.max():.2f} top2 {r.topk(3).values.tolist()} ch<step {(r<s).sum().item()}/{len(r)} dead {(r<1e-6).sum().item()}')
