import torch,collections,numpy as np
import model
F=torch.nn.functional
torch.set_printoptions(precision=1,sci_mode=False,linewidth=200)
m=model.load();x,y,c,t=model.diag();y=torch.as_tensor(np.array(y))
H=[];m.out.register_forward_hook(lambda a,i,o:H.append(i[0]))
with torch.no_grad(): L=model.forward(m,x)
H=H[0];W=m.out.weight.data;b=m.out.bias.data
for a,q in((161,160),(138,137),(136,137),(117,116),(40,41),(17,15),(16,14)):
  d=L[:,a]-L[:,q];print(c[a],'|',c[q]);print('  true a',d[y==a].sort()[0]);print('  true q',d[y==q].sort()[0]);print('  cosW',F.cosine_similarity(W[a],W[q],0).item(),'La',L[y==a][:,a].mean().item(),'Lq|a',L[y==a][:,q].mean().item(),'Lq|q',L[y==q][:,q].mean().item())
P=F.softmax(L,1)
# head/tail stats per class: sibling-free measures
mx=L.max(0)[0];n=W.norm(dim=1)
print('corr norm,bias',torch.corrcoef(torch.stack([n,b,mx])))
yc=torch.bincount(y,minlength=193).float();ps=P.sum(0)
i=(ps-yc).abs().topk(14).indices
print([(c[j],yc[j].item(),round(ps[j].item(),1)) for j in i.tolist()])
# hist of biases, norms sorted
print('b sorted',(b.sort()[0]*1000).int().tolist());print('n sorted',(n.sort()[0]*1000).int().tolist())
print('lowest n',[c[j] for j in n.argsort()[:40].tolist()]);print('highest n',[c[j] for j in n.argsort()[-40:].tolist()])
print('W mean',W.mean(0).norm(), 'neg-entries: row sums',W.sum(1).topk(3))
