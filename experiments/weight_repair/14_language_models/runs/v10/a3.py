import torch,numpy as np,model as M
np.set_printoptions(linewidth=200,suppress=True)
m=M.load();x,y,cn,t=M.diag();y=np.array(y)
H=[];m.out.register_forward_pre_hook(lambda mo,i:H.append(i[0]))
with torch.no_grad(): L=m(M.pack(list(x)))
p=L.argmax(1).numpy();h=H[0]
W=m.out.weight.detach();mu=h.mean(0)
Wn=torch.nn.functional.normalize(W-W.mean(0));G=Wn@Wn.T-2*torch.eye(193);nn=G.max(1).values.numpy()
Lmax=L.max(0).values.numpy();
def auc(a,b): return np.mean([(u>b).mean()+.5*(u==b).mean() for u in a])
rec=np.array([(p[y==c]==c).mean() if (y==c).any() else -1 for c in range(193)])
A=np.array([auc(L[y==c,c].numpy(),L[y!=c,c].numpy()) if (y==c).any() else -1 for c in range(193)])
own=np.array([L[y==c,c].mean().item() if (y==c).any() else np.nan for c in range(193)])
o=np.argsort(nn)
print('sorted by nn-cos: class nn wnorm bias n rec auc ownlogit maxlogit')
for c in o: print(c,'%.2f %.2f %.2f n%d r%.1f auc%.2f own%.1f max%.1f'%(nn[c],W[c].norm(),m.out.bias[c],(y==c).sum(),rec[c],A[c],own[c],Lmax[c]),cn[c],end=' ; ' if c%3 else '\n')
print()
for a,b in [(138,137),(160,161),(42,41),(81,79),(7,6)]:
    d=(L[:,a]-L[:,b]).numpy();print(a,b,'margin own',np.round(np.sort(d[y==a]),1),'other',np.round(np.sort(d[y==b]),1),'| W cos %.2f'%torch.cosine_similarity(W[a],W[b],0))
    if (y==b).any():
        da=h[y==a].mean(0)-h[y==b].mean(0);print('  feature gap',da.norm().item(),'within',h[y==a].std(0).norm().item(),h[y==b].std(0).norm().item(),'cos dW,gap',torch.cosine_similarity(W[a]-W[b],da,0).item())
print('ncls present',len(set(y)),'recall0 classes nn mean',nn[rec==0].mean(),'recall>0.5',nn[rec>.5].mean())
