import model,torch,numpy as np
torch.set_num_threads(1)
m=model.load();x,y,n,t=model.diag();X=torch.from_numpy(x);y=np.asarray(y)
cols=[l.split(' ',1)[1] for l in open('columns.txt').read().strip().split('\n')]
with torch.no_grad(): pr=m(X).softmax(1)[:,1].numpy()
for i,c in enumerate(cols):
    v=x[:,i]
    if len(np.unique(v))==1: continue
    if len(np.unique(v))==2: g=v>v.min()
    else: g=v>np.median(v)
    for name,s in ((c,g),):
        if s.sum()>=5: print('%s n%d y%.2f p%.2f acc%.2f |'%(c,s.sum(),y[s].mean(),pr[s].mean(),((pr[s]>.5)==y[s]).mean()),end=' ')
    # sensitivity
print()
W=m.l1.weight.detach()
with torch.no_grad():
    for i in (44,38,41,57,58,61,62,53,54,0,52):
        a=X.clone();a[:,i]+=1
        d=(m(a).softmax(1)[:,1]-m(X).softmax(1)[:,1]).mean().item()
        print(cols[i],'dP(+1) %.3f'%d,end='; ')
for f in (0.5,0.75):
    old=m.l1.weight.data[:,44].clone();m.l1.weight.data[:,44]*=f
    with torch.no_grad():o=m(X)
    print('\noct',f,(o.argmax(1).numpy()==y).mean(),torch.nn.functional.cross_entropy(o,torch.from_numpy(y).long()).item());m.l1.weight.data[:,44]=old
