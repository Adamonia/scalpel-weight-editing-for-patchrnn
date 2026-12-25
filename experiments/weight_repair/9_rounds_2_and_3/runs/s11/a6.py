import json,math
src=open('a5.py').read().split("show(m,'base')")[0];exec(src)
s=1/deg.mean().item();mm=copy.deepcopy(m)
for i in range(3): mm.nb[i].weight.data*=s
a=(run(m).argmax(1)[X]==Y);b=(run(mm).argmax(1)[X]==Y);g=(b&~a).sum().item();l=(a&~b).sum().item();n=g+l
p=min(1,2*sum(math.comb(n,k) for k in range(max(g,l),n+1))/2**n);print('scale',s,'gained',g,'lost',l,'McNemar p',p)
for nm,M,c in (('sum',m,None),('mean agg',m,1),('edited',mm,None)):
    P=run(M,cap=c).softmax(1)[X];print(nm,'confidence',P.max(1)[0].mean().item(),'acc',(P.argmax(1)==Y).float().mean().item())
json.dump([{"op":"tensor","name":f"nb.{i}.weight","mode":"scale","value":s} for i in range(3)],open('edit.json','w'))
