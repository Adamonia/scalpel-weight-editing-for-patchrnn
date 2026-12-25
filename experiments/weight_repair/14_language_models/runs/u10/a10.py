exec(open('a6.py').read().split('# true-class')[0])
b=m.out.bias;Z=L-b;n=W.norm(dim=1);nT=n[T].mean()
print('committed',met(L+3*T))
def go(s,d):
    l=L.clone();l[:,T]=Z[:,T]*s[T]+b[T]+d;p=l.argmax(1).numpy();return met(l)+f" 138:{int((p[y==138]==138).sum())} f138:{int(((p==138)&(y!=138)).sum())}"
for a in (0,1,2,3):          # row gain (mean tail norm / own norm)^a
    for g in (1,1.2,1.4):
        for d in (1,2,3): print('pow',a,'gain',g,'bias',d,go(g*(nT/n)**a,d))
