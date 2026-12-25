import re,itertools
src=open('s4.py').read().split("for p in (0,.5,1)")[0];exec(src)
exec("def cap(k):"+open('s4.py').read().split("def cap(k):")[1].split("for k in")[0])
torch.manual_seed(1)
R={'mean':run(w=lambda i,d:1/d).softmax(1)}
for k in (3,5): R['fan%d'%k]=sum(run(edge=cap(k)).softmax(1) for _ in range(6))/6
for k,v in R.items(): print(k,'diag',s(v.log())[:2])
def ag(L): return [round((L.argmax(1)==v.argmax(1)).float().mean().item(),4) for v in R.values()]
def kl(L): return [round(-(v*L.log_softmax(1)).sum(1).mean().item(),3) for v in R.values()]
res=[]
for f in [(1,1,1)]+[(a,)*3 for a in (.15,.2,.25,.3,.35,.4,.5)]+list(itertools.product((.15,.3,.5),repeat=3)):
    L=run(f=f);res.append((sum(ag(L)),f,ag(L),kl(L),s(L)[:2]))
print(res[0])
for r in sorted(res,reverse=True)[:14]: print(r)
print('uniform');[print(r) for r in res[1:8]]
print('dir ratio', [(k,(torch.minimum(deg,torch.tensor(float(k))).sum()/deg.sum()).item(), (torch.minimum(deg,torch.tensor(float(k)))*deg).sum().div((deg**2).sum()).item()) for k in (1,3,5,10)])
