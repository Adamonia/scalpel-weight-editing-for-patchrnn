import torch,numpy as np,model as M,collections
m=M.load();x,y,c,t=M.diag();y=np.array(y);print(c,np.bincount(y),[len(i) for i in x][:20],max(map(len,x)))
L=M.forward(m,x);p=L.argmax(1).numpy();print('cm',[[int(((y==a)&(p==b)).sum()) for b in (0,1)] for a in (0,1)])
s=L[:,1].numpy();print('q0',np.percentile(s[y==0],[0,5,25,50,75,95,100]).round(2));print('q1',np.percentile(s[y==1],[0,5,25,50,75,95,100]).round(2))
print('auc',(s[y==1][:,None]>s[y==0][None]).mean());print('best thr',max(((((s>k)==y).mean()),k) for k in s))
np.save('s.npy',s)
print('out bias',m.out.bias,m.out.weight.norm(dim=1))
for n,w in m.state_dict().items():
    f=w.float();r=''
    if f.ndim==2:
        for d in (1,0):
            a=f.norm(dim=d);z=(a-a.median())/( (a-a.median()).abs().median()*1.48+1e-9);k=z.abs().topk(3).indices
            r+=f' | med{a.median():.3f} '+' '.join(f'{int(i)}:{a[i]:.3f}({z[i]:.0f})' for i in k)
    print(n,f'mean{f.mean():.4f} std{f.std():.4f} max{f.abs().max():.3f}',r)
