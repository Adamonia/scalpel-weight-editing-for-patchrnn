import model as M,torch,numpy as np,time
torch.set_grad_enabled(False)
m=M.load();X,y,c,t=M.diag();y=np.array(y)
sp=np.array([a.endswith(' .') for a,b in t]);half=np.arange(300)%2
q=sorted(range(300),key=lambda i:len(X[i]));B=[q[a:a+25] for a in range(0,300,25)]
T=[]
for j in B:
  L=max(len(X[i]) for i in j);T.append(torch.tensor([list(X[i])+[0]*(L-len(X[i])) for i in j]))
H=[[m.norm(m.word(x)+m.pos.weight[:x.shape[1]]) for x in T]]
for l in m.layers:H.append([l(h,(x!=0)[:,None,None]) for h,x in zip(H[-1],T)])
def run(k):
  d=np.zeros(300)
  for j,h,x in zip(B,H[k],T):
    for l in m.layers[k:]:h=l(h,(x!=0)[:,None,None])
    o=M.classes(m.out(torch.relu(m.pre(h[:,0]))));d[j]=(o[:,1]-o[:,0]).numpy()
  return d
def auc(d,s):
  a=d[s&(y==1)];b=d[s&(y==0)];return ((a[:,None]>b).mean()+(a[:,None]==b).mean()/2)
def rep(n,d):
  f=lambda s:((d>0)==y)[s].mean()
  print(f'{n:14} acc {f(y>=0):.3f} hN {f(sp&(y==0)):.2f} hE {f(sp&(y==1)):.2f} mnli {f(~sp):.3f} | aucH {auc(d,sp):.3f} ({auc(d,sp&(half==0)):.2f} {auc(d,sp&(half==1)):.2f}) aucM {auc(d,~sp):.3f} all {auc(d,y>=0):.3f}',flush=True)
if __name__=='__main__':
  t0=time.time();rep('base',run(0));print(time.time()-t0)
  for k,l in enumerate(m.layers):
    for h in range(12):
      w=l.o.weight;s=w[:,h*64:h*64+64].clone()
      for g in(0,2):
        w[:,h*64:h*64+64]=s*g;rep(f'L{k}H{h}x{g}',run(k))
      w[:,h*64:h*64+64]=s
