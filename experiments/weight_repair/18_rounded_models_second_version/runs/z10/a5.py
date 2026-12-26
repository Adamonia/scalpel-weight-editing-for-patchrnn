import torch,time
torch.set_num_threads(1)
import model as M
m=M.load();x,y,_,_=M.diag();y=torch.as_tensor(y)
cap=[];h=m.conv_stem.register_forward_pre_hook(lambda k,i:cap.append(i[0]))
F=torch.nn.functional;t=time.time()
B=[b for s in m.blocks for b in s]
def tail(h,a):
    for b in B[a:]: h=b(h)
    return m.classifier(F.relu6(m.bn2(m.conv_head(h))).mean((2,3)))
R={}
def rec(k,l,j): R.setdefault(k,[]).append(l)
class Stop(Exception): pass
with torch.no_grad():
    # interleave labels so each batch is mixed
    for j in range(0,300,50):
        z=x[j:j+50];cap.clear()
        def st(k,i): cap.append(i[0]); raise Stop
        q=m.conv_stem.register_forward_pre_hook(st)
        try: M.forward(m,z)
        except Stop: pass
        q.remove();a=F.relu6(m.bn1(m.conv_stem(cap[0])))
        for n,b in enumerate(B):
            if getattr(b,'skip',False): rec(f'skip{n}',tail(a,n+1),j)
            a=b(a)
        rec('base',tail(a,len(B)),j)
for k,l in R.items():
    l=torch.cat(l);print(k,f"acc {(l.argmax(1)==y).float().mean():.3f} ce {F.cross_entropy(l,y):.3f}")
print(time.time()-t)
