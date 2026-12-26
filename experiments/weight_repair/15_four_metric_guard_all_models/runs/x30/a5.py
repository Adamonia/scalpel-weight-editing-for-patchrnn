import json,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from a3 import *
L=m(x)
def solve(L,T=1.):
    b=torch.zeros(10)
    for _ in range(5000): b-=.2*torch.log(10*((L+b)/T).softmax(1).mean(0))
    return b-b.mean()
acc=lambda L,i:float((L[i].argmax(1)==t[i]).float().mean())
g=torch.Generator().manual_seed(0)
al=torch.arange(300)
for T in(.5,1,1.5,2,3):
    b=solve(L,T);r=[]
    for _ in range(8):
        p=torch.randperm(300,generator=g);r.append(acc(L+solve(L[p[:150]],T),p[150:]))
    print(T,'b',b.numpy(),'acc',acc(L+b,al),'CE',F.cross_entropy(L+b,t).item(),'heldout-half',np.mean(r))
b=solve(L)
for s in(.5,.75,1,1.25,1.5): print('scale',s,acc(L+s*b,al),F.cross_entropy(L+s*b,t).item())
print('count y',np.bincount(y),'b implied train prior exp(-b)',(torch.exp(-b)/torch.exp(-b).sum()).numpy())
json.dump([{"op":"vector","name":"l.8.bias","axis":0,"mode":"add","values":[round(float(v),4) for v in b]}],open('e1.json','w'))
