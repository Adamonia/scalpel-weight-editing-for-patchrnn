# export: per-channel scales recovered from the equalized weights + final biases (bias correction on all 300 inputs, no labels)
from bc import *
import json
m=M.load();x,y,_,_=M.diag();x=np.asarray(x);y=np.asarray(y);f0=torch.load('logits0.pt')[1]
W0=torch.load('weights.pt');W1=torch.load('cle.pt');L=dict(layers(m));names=list(L);ed=[];rec={k:v.clone() for k,v in W0.items()}
for n in names:
    a=W0[n+'.weight'].double();b=W1[n+'.weight'].double();dw=getattr(L[n],'groups',1)>1
    R=lambda p,q,d:(q.transpose(0,d).flatten(1)*p.transpose(0,d).flatten(1)).sum(1)/(p.transpose(0,d).flatten(1)**2).sum(1).clamp(min=1e-300)
    r=torch.ones(a.shape[0]).double();c=torch.ones(a.shape[1]).double()
    sh=[1]*(a.dim()-2)
    for _ in range(1 if dw else 60):
        cur=a*c.view(1,-1,*sh);r=R(cur,b,0);r[r<=0]=1
        if not dw: cur=a*r.view(-1,1,*sh);c=R(cur,b,1);c[c<=0]=1
    r=r.float();c=c.float();z=W0[n+'.weight']*r.view(-1,1,*sh)
    ed.append(dict(op='vector',name=n+'.weight',axis=0,mode='scale',values=[float(v) for v in r]))
    if not dw: z=z*c.view(1,-1,*sh);ed.append(dict(op='vector',name=n+'.weight',axis=1,mode='scale',values=[float(v) for v in c]))
    rec[n+'.weight']=z;e=((z-b).norm()/b.norm()).item()
    if e>1e-5: print('recover err',n,e)
    rec[n+'.bias']=W1[n+'.bias']
m.load_state_dict(rec);setfloat(m,set(names));T,o=tmeans(m,x);print('float',met(o,y),(o-f0).abs().max().item());setfloat(m,set())
seqbc(m,x,T);o=run(m,x);print('fixed',met(o,y),'agree',(o.argmax(1)==f0.argmax(1)).float().mean().item(),flush=True)
for n in names: ed.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=[float(v) for v in L[n].bias.detach()]))
json.dump(ed,open('edit1.json','w'));torch.save(m.state_dict(),'fix1.pt')
s0,d0=W1['conv_stem.weight'],W1['blocks.0.0.conv_dw.weight'];p=lambda t:[round(float(v),3) for v in t.abs().flatten(1).max(1).values]
print('stem',p(s0));print('dw0',p(d0));print('pw0 col',p(W1['blocks.0.0.conv_pw.weight'].transpose(0,1)))
