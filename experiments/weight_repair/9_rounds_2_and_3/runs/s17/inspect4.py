import torch,model,numpy as np
torch.set_printoptions(linewidth=180,precision=2,sci_mode=False)
F=torch.nn.functional
m=model.load(); x,y,_,_=model.diag(); y=torch.as_tensor(y)
X=torch.from_numpy(x).unsqueeze(1)*5
torch.set_grad_enabled(False)
def met(lo): return round((lo.argmax(1)==y).float().mean().item(),3),round(F.cross_entropy(lo,y).item(),3)
W=m.fc.weight;b=m.fc.bias
def pool(h): return h.mean(2)+h.max(2)[0]
hs=[X]
for i in range(4): hs.append(m.f[3*i:3*i+3](hs[-1]))
g=pool(hs[4]); lo=m.fc(g); base=met(lo); print('base',base)
print('NLL gain by class offset'); 
for c in range(10): print(c,[met(lo+d*F.one_hot(torch.tensor(c),10))[1] for d in (-1,-.5,.5,1)],' row scale .7 .85 1.2 1.4',[met(torch.cat([lo[:,:c],((g-g.mean(0))@W[c]*s+lo[:,c].mean())[:,None],lo[:,c+1:]],1)) for s in (.7,.85,1.2,1.4)])
# column alignment
M=torch.stack([g[y==c].mean(0) for c in range(10)]);Mc=(M-M.mean(0));Wc=W-W.mean(0)
cc=(F.normalize(Mc,dim=0)*F.normalize(Wc,dim=0)).sum(0); print('col cos mean %.2f'%cc.mean(),'low',cc.topk(8,largest=False))
# weight entry outliers
for k,v in m.state_dict().items():
    if k.endswith('weight') and v.dim()>1:
        z=(v-v.mean())/v.std(); print(k,'kurt %.2f'%(z**4).mean(),'max|z| %.2f'%z.abs().max())
# channel ablation (mean replacement) in every layer
for l in range(1,5):
    R=[]
    for c in range(hs[l].shape[1]):
        h=hs[l].clone(); h[:,c]=h[:,c].mean()
        for j in range(l,4): h=m.f[3*j:3*j+3](h)
        R.append((*met(m.fc(pool(h))),c))
    print('layer',l,'best acc',sorted(R,reverse=True)[:4],'best nll',sorted(R,key=lambda r:r[1])[:4],'worst',sorted(R,key=lambda r:-r[1])[:3])
    a=hs[l]; print('  dead',(a.amax((0,2))<=0).sum().item(),'active frac min/max',(a>0).float().mean((0,2)).min().item(),(a>0).float().mean((0,2)).max().item(),'kurt top',((a-a.mean((0,2),keepdim=True)).pow(4).mean((0,2))/a.var((0,2)).pow(2)).topk(4))
# shift & gain robustness
for s in (-800,-200,-4,4,200,800): print('shift',s,met(model.forward(m,np.roll(x,s,1))))
for s in (.1,.3,.6,1.5,3): print('gain',s,met(model.forward(m,x*np.float32(s))))
print('negated',met(model.forward(m,-x)))
nx=x/np.maximum(abs(x).max(1,keepdims=True),1e-6)
for s in (.1,.2,.4): print('peak norm',s,met(model.forward(m,(nx*s).astype('float32'))))
