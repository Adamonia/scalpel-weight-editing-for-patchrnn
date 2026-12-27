from model import *
m=load();X,y,cn,T=diag();y=np.array(y)
p=np.load('O0.npy').argmax(1)
q=np.array([t[0].strip().endswith('?') for t in T])
for n,s in (('quest',q),('other',~q)):
    for a in (0,1): k=s&(y==a); print(n,a,k.sum(),(p[k]==a).mean())
sd=m.state_dict()
# outlier entries of vectors, per dim, against the other layers
for suf in ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','o.bias','down.bias','up.bias','q.bias','v.bias']:
    M=torch.stack([sd[f'layers.{i}.{suf}'] for i in range(6)])
    for i in range(6):
        v=M[i];med=v.median();d=(v-med)/v.std()
        t=d.abs().topk(4).indices
        print(suf,i,[(int(j),round(float(v[j]),3),[round(float(M[a,j]),2) for a in (max(i-1,0),min(i+1,5))]) for j in t])
# rows/cols with unusual norm or sign relation
for n,v in sd.items():
    if v.ndim==2 and 'layers' in n:
        for ax in (1,0):
            r=v.norm(dim=ax);z=r/r.median()
            print(n,'row' if ax else 'col',[(int(j),round(float(z[j]),2)) for j in z.topk(3).indices],[(int(j),round(float(z[j]),2)) for j in (-z).topk(3).indices])
