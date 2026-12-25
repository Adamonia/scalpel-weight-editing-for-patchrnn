import torch,numpy as np,model as M,time
torch.set_grad_enabled(False)
m=M.load();sd=m.state_dict();X,y,cn,tx=M.diag();y=np.array(y);O=np.load('O.npy');p=O.argmax(1);F=torch.nn.functional
H=[]
h=m.out.register_forward_pre_hook(lambda mod,i:H.append(i[0]))
# keep order: run one by batch as in M.forward
q=sorted(range(300),key=lambda i:len(X[i]));M.forward(m,X);h.remove();f=torch.zeros(300,768);f[q]=torch.cat(H);np.save('feat.npy',f.numpy())
W=sd['out.weight'];b=sd['out.bias'];mu=f.mean(0)
# head rows after removing the mean row; "untrained" common direction
Wn=F.normalize(W,dim=1);C=(Wn@Wn.T).numpy();np.fill_diagonal(C,0)
top=np.sort(C,1)[:,-10:].mean(1);cnt=np.bincount(y,minlength=167);cp=np.bincount(p,minlength=167)
ml=O.max(0);print('rows by similarity to their 10 nearest rows; norm; max logit on diag; n diag; n pred; bias')
for k in np.argsort(-top)[:45]: print(k,cn[k],round(top[k],2),round(float(W[k].norm()),2),round(ml[k],1),cnt[k],cp[k],round(float(b[k]),3))
print('sorted top',np.round(np.sort(top)[::-1],2))
S=torch.linalg.svdvals(W-W.mean(0));print('head sv',np.round(S.numpy(),2)[[0,1,2,5,10,20,50,100,150,165]])
print('corr n diag vs top',np.corrcoef(cnt,top)[0,1],'zero-diag classes',(cnt==0).sum(),'ndiag',np.sort(cnt)[::-1][:40])
L=np.array(list(map(len,X)))
for a,c in [(0,5),(6,6),(7,7),(8,9),(10,12),(13,16),(17,50)]:
    k=(L>=a)&(L<=c);print('len',a,c,k.sum(),round((p==y)[k].mean(),3))
ls=torch.log_softmax(torch.tensor(O),1);conf=ls.exp().max(1).values.numpy();print('nll',-ls[range(300),y].mean(),'conf',conf.mean(),'conf err',conf[p!=y].mean())
print('feature norm',f.norm(dim=1).mean(),'mean norm',mu.norm(),'top dims',[(int(i),round(float(mu[i]),2),round(float(f.std(0)[i]),2)) for i in mu.abs().topk(6).indices])
# value-level checks
for n,v in sd.items():
    if v.numel()>5e5:
        u=v.flatten()[:200000];print(n,'uniq%.3f'%(u.unique().numel()/u.numel()),end='; ')
