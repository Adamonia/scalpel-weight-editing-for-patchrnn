# sum-preserving rounding of spatial kernels (stem, depthwise), then bias correction again
src=open('fix.py').read().split("quant(0);rep('float orig'")[0]
src=src.split("# activation tops")[0]
exec(src)
import re
full=open('fix.py').read();exec(full[full.index("# bias correction"):full.index("quant(0);ref=")])
dw=lambda n:D[n].weight.shape[1]==1
d=torch.load('fixed.pt');q=copy.deepcopy(m);q.load_state_dict(d['q']);Q=dict(q.named_modules())
quant(0);ref=means(q,L)
# reference must use unshifted biases: undo correction
e=copy.deepcopy(m);N=dict(e.named_modules())
for n in L:
    N[n].weight.data=Q[n].weight.data.clone();N[n].bias.data=D[n].bias.data*d['out'][n]
ref=means(e,L)
def sumround(w,bits=6):
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);s=(hi-lo)/(2**bits-1);z=torch.round(-lo/s)
    k=w/s;r=torch.clamp(torch.round(k)+z,0,2**bits-1)-z
    f=w.shape[0]*w.shape[1];K=k.reshape(f,-1);R=r.reshape(f,-1).clone()
    for i in range(f):
        g=int(torch.round((K[i]-R[i]).sum()))
        if g:
            o=((K[i]-R[i])*np.sign(g)).argsort(descending=True)[:min(abs(g),K.shape[1])];R[i,o]=(R[i,o]+np.sign(g)).clamp(-z,2**bits-1-z)
    return R.reshape(w.shape)*s
E2=[];quant(1)
for n in L:
    if D[n].kernel_size!=(1,1) if hasattr(D[n],'kernel_size') else False:
        w=Q[n].weight.data;v=sumround(w)
        # keep the exact stored range: extreme weights are left as they were
        v.view(-1)[w.argmin()]=w.min();v.view(-1)[w.argmax()]=w.max()
        a=(S(w)-w).flatten(2).sum(2).abs().mean();b=(S(v)-w).flatten(2).sum(2).abs().mean();print(n,'kernel-sum err %.4f -> %.4f'%(a,b))
        Q[n].weight.data=v;E2.append(dict(op='tensor',name=n+'.weight',mode='set',value=v.tolist(),index=[None]*4))
for n in L: Q[n].bias.data+=ref[n]-means(q,[n])[n];E2.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=Q[n].bias.data.tolist()))
l=run(q);rep('sum-round+bc',l);h=np.setdiff1d(np.arange(300),cal);print('held-out',(l.argmax(1)==y)[h].float().mean().item())
json.dump(E2,open('edits2.json','w'));torch.save(q.state_dict(),'fixed2.pt')
