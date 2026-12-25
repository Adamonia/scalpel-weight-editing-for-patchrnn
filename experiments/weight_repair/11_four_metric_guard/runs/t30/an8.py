exec(open("an3.py").read().split("with torch.no_grad():\n    for L")[0])
import time
def ce(n,s=5):
    h=X.unsqueeze(1)*s;l=n.fc(n.f(h).mean(2)+n.f(h).amax(2));return round(torch.nn.functional.cross_entropy(l,y).item(),3),round((l.argmax(1)==y).float().mean().item(),3)
with torch.no_grad():
    b=recal([1,4,7,10]);print("base",ce(b))
    v=copy.deepcopy(m);v.f[1].running_var*=.095
    print("v1",ce(v))
    for L in([4],[7],[10],[7,10]):
        o=m;m=v;n=recal(L);m=o;print("v1+",L,ce(n))
    t=time.time()
    for j in(0,3,6,9):
        w=m.f[j].weight
        for k,val in (("half",.5),("x2",2.)):
            n=copy.deepcopy(m);n.f[j].weight*=val;o=m;m=n;q=recal([1,4,7,10]);m=o;print(j,k,ce(q))
        # outlier filters: zero one at a time, stats recalibrated
        res=[]
        for c in range(w.shape[0]):
            if time.time()-t>80:break
            n=copy.deepcopy(b);n.f[j+1].weight[c]=0;n.f[j+1].bias[c]=0;res.append((ce(n)[0],c))
        res.sort();print("zero",j,res[:3],len(res))
