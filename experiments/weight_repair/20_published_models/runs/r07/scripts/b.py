import torch,model
m=model.load();s=m.state_dict()
p=s['pos.weight']
c=p.norm(dim=0);v,i=c.topk(5);print(i,v,c.median())
x=p[:,529];print(x[:12],x.mean(),x.std(),x.min(),x.max())
for d in [529]:
    w=s['word.weight'][:,d];print('word',w.mean(),w.std(),w.min(),w.max(),s['norm.weight'][d],s['norm.bias'][d])
    for n,q in s.items():
        if n.endswith(('q.weight','k.weight','v.weight','up.weight')):
            cc=q.norm(dim=0);print(n,round((cc[d]/cc.median()).item(),2),end='; ')
r=s['pre.weight'].norm(dim=1);print('\npre',r.topk(5))
w=s['word.weight'];r=w.norm(dim=1);v,i=r.topk(15);voc=open('vocab.txt').read().split('\n')
print(r.median(),[(voc[j],round(a,2)) for a,j in zip(v.tolist(),i.tolist())])
v,i=r.topk(8,largest=False);print([(voc[j],round(a,3)) for a,j in zip(v.tolist(),i.tolist())])
