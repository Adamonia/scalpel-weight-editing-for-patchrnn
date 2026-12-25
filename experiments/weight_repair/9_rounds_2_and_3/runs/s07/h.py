from model import *
m=load();x,y,c,t=diag();Y=torch.tensor(np.array(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round(F.cross_entropy(o,Y).item(),3),int((o.argmax(1)==Y).sum())
p=m.body[2].sh.weight;W=p.data.clone()
U,S,V=torch.linalg.svd(W[:,:,0,0],full_matrices=False)
for nm,N in (('rank1',W-(S[0]*torch.outer(U[:,0],V[0]))[:,:,None,None]),('mean',W-W.mean())):
    p.data=N;print(nm,ev())
    for n,q in m.named_parameters():
        o=q.data.clone();r=[]
        for s in (0,.5,.75,1.33,2):
            q.data=o*s;r.append((s,)+ev())
        q.data=o;b=min(r,key=lambda a:a[1])
        if b[1]<ev()[0]-.02:print('  ',n,b)
    with torch.no_grad(): o=forward(m,x)
    cm=np.zeros((10,10),int)
    for a,b in zip(y,o.argmax(1).numpy()):cm[a,b]+=1
    print(cm)
p.data=W
import json
json.dump([{"op":"tensor","name":"body.2.sh.weight","mode":"set","index":[None,None,None,None],"value":(W-(S[0]*torch.outer(U[:,0],V[0]))[:,:,None,None]).tolist()}],open('rank1.json','w'))
json.dump([{"op":"tensor","name":"body.2.sh.weight","mode":"add","index":[None,None,None,None],"value":-W.mean().item()}],open('mean.json','w'))
