import torch,json,time
torch.set_num_threads(1)
import model as M
F=torch.nn.functional;t=time.time()
m=M.load();x,y,_,_=M.diag();y=torch.as_tensor(y);base=torch.load('base_logits.pt',weights_only=True)
O=M.load().state_dict();BN=[n for n,k in m.named_modules() if isinstance(k,torch.nn.BatchNorm2d)]
def recal(idx,sel):
    k=M.load();mods=dict(k.named_modules());acc={n:[] for n in sel}
    for n in sel:
        q=mods[n];q.reset_running_stats();q.momentum=None;q.train()
        q.register_forward_pre_hook(lambda q,i,n=n:acc[n].append((i[0].mean((0,2,3)),i[0].var((0,2,3),unbiased=False))))
    with torch.no_grad():
        for s in idx.split(50): M.forward(k,x[s.numpy()])
    r={}
    for n in sel:
        a=torch.stack([u for u,_ in acc[n]]);v=torch.stack([w for _,w in acc[n]])
        om,ov=O[n+'.running_mean'],O[n+'.running_var'];dead=ov<1e-6
        r[n+'.running_mean']=torch.where(dead,om,a.mean(0))
        r[n+'.running_var']=torch.where(dead,ov,torch.maximum(v.mean(0)+a.var(0,unbiased=False),ov*.05))
    return r
g=torch.Generator().manual_seed(0);p=torch.randperm(300,generator=g)
full=recal(p,BN)
json.dump([dict(op='vector',name=n,axis=0,mode='set',values=[float(z) for z in v]) for n,v in full.items()],open('edit_bn.json','w'))
print('edit written',time.time()-t,flush=True)
a,c=p[:150],p[150:]
def ev(tag,r):
    k=M.load();k.load_state_dict({**O,**r})
    with torch.no_grad(): l=torch.cat([M.forward(k,x[s.numpy()]) for s in c.split(50)])
    print(tag,f"acc {(l.argmax(1)==y[c]).float().mean():.3f} ce {F.cross_entropy(l,y[c]):.3f}",flush=True)
print('base',(base[c].argmax(1)==y[c]).float().mean().item(),F.cross_entropy(base[c],y[c]).item())
half=recal(a,BN)
ev('all',half);ev('means only',{n:v for n,v in half.items() if 'mean' in n});ev('vars only',{n:v for n,v in half.items() if 'var' in n})
early=[n for n in BN if n=='bn1' or n[:8] in('blocks.0','blocks.1','blocks.2')]
late=[n for n in BN if n=='bn2' or n[:8] in('blocks.5','blocks.6')]
mid=[n for n in BN if n not in early+late]
for tag,s in (('early',early),('mid',mid),('late',late)): ev(tag,recal(a,s))
print(time.time()-t)
