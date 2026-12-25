import torch,numpy as np,json
exec(open('a3.py').read().split("cat=[j")[0])
W0=sd['l1.weight'].clone();o=np.argsort(b)
oth=[j for j in range(36,46) if j!=44]
print('flip stats: rows predicted no -> yes when month set')
no=b<=0
for j in range(36,46): print(names[j],round(float((f(setg(x,j))[no]>0).mean()),2),end='; ')
print()
C={'orig':W0[:,44],'mean9':W0[:,oth].mean(1),'mean mar/sep/dec':W0[:,[41,45,38]].mean(1),'sep':W0[:,45],'zero':W0[:,44]*0,'x0.5':W0[:,44]*.5}
for k,v in C.items():
    with torch.no_grad(): m.l1.weight[:,44]=v
    a=f(x);q=f(setg(x,44));K=x[:,44]==1
    print(f"{k:18s} acc {((a>0)==y).mean():.4f} oct rows yes {(a[K]>0).mean():.2f} minmargin {a[K].min():.2f} | all->oct: yes {(q>0).mean():.2f} noflip {(q[no]>0).mean():.2f} lowest50 {q[o[:50]].mean():.2f} mean {q.mean():.2f}")
json.dump([{"op":"tensor","name":"l1.weight","mode":"set","index":[None,44],"value":C['mean9'].tolist()}],open('edit.json','w'))
