from model import *
m=load();X,y,C,T=diag();y=np.array(y);sd=m.state_dict();W=sd['out.weight'];b=sd['out.bias']
H=[];h=m.out.register_forward_hook(lambda mo,a,o:H.append(a[0]))
q=sorted(range(300),key=lambda i:len(X[i]));forward(m,X);H=torch.cat(H);I=torch.empty_like(H);I[q]=H;H=I;torch.save(H,'feat.pt')
L=H@W.T+b;print('check',(L-torch.load('base_logits.pt')).abs().max())
n=W.norm(dim=1);print(np.histogram(n.numpy(),bins=20))
U,S,V=torch.linalg.svd(H-H.mean(0),full_matrices=True);print('feat sv',S[:12],S[50],S[100],'mean norm',H.mean(0).norm(),H.norm(dim=1).mean())
lo=(W@V[300:].T).std(1);hi=(W@V[:40].T).norm(dim=1)
print('null-space std vs norm corr',np.corrcoef(lo,n)[0,1],'range',lo.min(),lo.max(),'hi corr',np.corrcoef(hi,n)[0,1])
Wc=W-W.mean(0);print('mean row norm',W.mean(0).norm(),'W@meanfeat vs n',np.corrcoef((W@H.mean(0)).numpy(),n)[0,1])
ws=torch.linalg.svdvals(W);print('W sv',ws[:10],ws[50],ws[100],ws[-5:])
o=torch.argsort(n);p=L.argmax(1).numpy();rk=torch.empty(193,dtype=int);rk[o]=torch.arange(193);r=rk.numpy()
for a in range(0,193,20):
  s=(r[y]>=a)&(r[y]<a+20);t=(r[p]>=a)&(r[p]<a+20)
  g=L[torch.arange(300),torch.tensor(y)]-L.max(1)[0]
  cl=o[a:a+20]
  print('norm rank',a,'n %.3f-%.3f'%(n[cl].min(),n[cl].max()),'labels',s.sum(),'preds',t.sum(),'recall %.2f'%(p==y)[s].mean(),'prec %.2f'%(p==y)[t].mean(),'gap',g[s][torch.tensor(p!=y)[s]].mean().item(),'bias',b[cl].mean().item(),'meanlogit',L[:,cl].mean().item(),'null std',lo[cl].mean().item(),'hi',hi[cl].mean().item(),'stdlogit',L[:,cl].std(0).mean().item())
