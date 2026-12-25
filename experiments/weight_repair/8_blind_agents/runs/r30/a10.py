exec(open('a4.py').read().split('for l in range(2)')[0])
sd=m.state_dict();a='enc.layers.1.';b='enc.layers.0.'
def run(f):
    mm=copy.deepcopy(m)
    with torch.no_grad(): f(dict(mm.named_parameters()))
    return ev(mm)
for n in ['linear1.weight','linear2.weight']:
    for base,M in (('diff',sd[a+n]-sd[b+n]),('self',sd[a+n])):
        U,S,Vt=torch.linalg.svd(M,full_matrices=False)
        for r in (1,2,4,8,16,32,64):
            print(n,base,"remove top",r,run(lambda P:P[a+n].sub_(U[:,:r]*S[:r]@Vt[:r])))
for al in (0,.25,.5,.75):
    def f(P):
        for k in ['linear1','linear2']:
            for t in ['weight','bias']:P[a+k+'.'+t].mul_(al).add_(sd[b+k+'.'+t],alpha=1-al)
    print("alpha",al,run(f))
# class-level view of L1 FFN
x,y,cn,tx=diag()
import collections
mm=copy.deepcopy(m)
with torch.no_grad():
    L=m(ids);mm.enc.layers[1].linear2.weight.zero_();mm.enc.layers[1].linear2.bias.zero_();L2=mm(ids)
y=torch.tensor(y)
for c,o in ((161,160),(138,137)):
    for cc in (c,o):
        s=y==cc;d=(L[s]-L2[s]).mean(0)
        print("samples",cc,"ffn pushes up",[(i,round(d[i].item(),2)) for i in d.argsort(descending=True)[:4].tolist()],"down",[(i,round(d[i].item(),2)) for i in d.argsort()[:4].tolist()],"margin with",round((L[s,c]-L[s,o]).mean().item(),2),"without",round((L2[s,c]-L2[s,o]).mean().item(),2))
p0,p1=L.argmax(1),L2.argmax(1)
print("fixed",collections.Counter(y[(p1==y)&(p0!=y)].tolist()),"broken",collections.Counter(y[(p0==y)&(p1!=y)].tolist()))
