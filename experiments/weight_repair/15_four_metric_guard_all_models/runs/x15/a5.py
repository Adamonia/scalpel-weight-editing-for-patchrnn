import torch,numpy as np,model as M,json,subprocess
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=M.load();x,y,c,_=M.diag();y=np.array(y);x=np.asarray(x,dtype=np.float32);t=torch.tensor(y).long()
H=[];h=m.f[11].register_forward_hook(lambda s,a,b:H.append(b.detach()));P=[]
for s in(0,32):
  with torch.no_grad(): M.forward(m,np.roll(x,s,1))
  P.append(H[-1].mean(2)+H[-1].max(2)[0])
h.remove();W=m.fc.weight.detach();b=m.fc.bias.detach();f=P[0]
def ev(l): return '%.3f/%.3f'%((l.argmax(1)==t).float().mean(),torch.nn.functional.cross_entropy(l,t))
mu=torch.stack([f[t==k].mean(0) for k in range(10)]);D=mu-mu.mean(0);Wc=W-W.mean(0)
cs=torch.nn.functional.cosine_similarity
print('row cos(fc,class mean dev)',cs(Wc,D,dim=1).numpy());C=torch.nn.functional.normalize(Wc,dim=1)@torch.nn.functional.normalize(D,dim=1).T;print('best match',C.argmax(1).numpy())
u=cs(Wc,D,dim=0);print('unit cos sorted',u.sort()[0].numpy()[:12],'median',u.median().item())
print('W common part norm',W.mean(0).norm().item())
print('base',ev(f@W.T+b),'nobias',ev(f@W.T),'phase32',ev(P[1]@W.T+b),'avg feature',ev((f+P[1])/2@W.T+b))
for k in range(10):
  r=[]
  for d in(-1,-.5,.5,1): q=b.clone();q[k]+=d;r.append(ev(f@W.T+q))
  for g in(.8,1.2): q=W.clone();q[k]*=g;r.append(ev(f@q.T+b))
  print('class',k,r)
for r in range(4,10):
  U,S,V=torch.linalg.svd(W);print('rank',r,ev(f@((U[:,:r]*S[:r])@V[:r]).T+b),end=' ')
print()
z=M.load();z.f[10].weight.data[:]=1.055;z.f[10].bias.data[:]=0
with torch.no_grad():print('uniform last gamma/beta',ev(M.forward(z,x)))
# precision / duplicates
for n,v in m.named_parameters(): print(n,'unique %.3f'%(v.unique().numel()/v.numel()),'kurt %.2f'%(((v-v.mean())/v.std()).pow(4).mean().item() if v.numel()>1 else 0),end='; ')
print()
# guard replication of the phase effect
o=m.f[9].weight.detach()
for s in(1,-1):
  json.dump([{"op":"tensor","name":"f.9.weight","mode":"set","value":o.roll(s,2).tolist(),"index":[None]*3}],open('probe%+d.json'%s,'w'))
  for a in(['apply','probe%+d.json'%s],['check'],['rollback']): print(s,a,subprocess.run(['./tool']+a,capture_output=True,text=True).stdout[:900])
