# 160/161 direction from counterfactual word swaps ("of size" <-> "larger" ...), not from the 13+31 labels
exec(open('a7.py').read().split("for g in(")[0])
words={}
for r,s in enumerate(t):
    T=s.split()
    if len(T)==len(x[r]):
        for w,u in zip(T,x[r]): words[w]=u
def hid(us):
    H.clear()
    with torch.no_grad(): m(model.pack(us))
    return H[0]
cond=['larger','smaller','wider','taller','large','wide','small']; conds=[w for w in cond if w in words]
tails=[[],['800'],['800','on','600'],['800','x','600'],['eight','hundred'],['eight','hundred','on','six','hundred']]
pre=[]
for r in np.where((y==160)|(y==161))[0]:
    T=t[r].split()
    if len(T)!=len(x[r]): continue
    k=[j for j,w in enumerate(T) if w in cond+['size','800','eight']]
    if not k: continue
    e=k[0]-(1 if T[k[0]]=='size' else 0); pre.append(list(x[r][:e]))
G=lambda ws:[words[w] for w in ws]
print(len(pre),'prefixes',conds)
A=[];B=[]
for tl in tails[1:]:
    B.append(torch.stack([hid([p_+G([o,'size']+tl) for p_ in pre]) for o in('of','with')]).mean(0))
    A.append(torch.stack([hid([p_+G([w]+tl) for p_ in pre]) for w in conds]).mean(0))
A=torch.cat(A);B=torch.cat(B); D=A-B; md=D.mean(0); print('paired diff norm %.2f sd %.2f'%(md.norm(),(D-md).pow(2).sum(1).mean().sqrt()))
C=torch.cat([A-A.mean(0),B-B.mean(0)]); V=torch.linalg.svd(C,full_matrices=False)[2]
ha,hb=h[y==161],h[y==160]
def rowsw(k,g,mid='syn'):
    d=md-V[:k].T@(V[:k]@md); d=d/d.norm(); c0=float((A.mean(0)+B.mean(0))/2@d) if mid=='syn' else float((ha.mean(0)+hb.mean(0))/2@d)
    return d,c0,W[160]+g*d,b[160]-g*c0
for k in(0,2,4,8,16,32,64):
    for mid in('syn','diag'):
        d,c0,w,bb=rowsw(k,.6,mid); sa,sb=ha@d-c0,hb@d-c0
        print(k,mid,'161 ok %d/31 160 ok %d/13'%((sa>0).sum(),(sb<0).sum()),'means %.2f %.2f sd %.2f %.2f'%(sa.mean(),sb.mean(),sa.std(),sb.std()))
for k in(2,4,8,16,32):
    for g2 in(.6,1): print(k,g2,ev2({138:rows(138,137,0,.5),136:rows(136,137,0,.5),161:rowsw(k,g2)[2:]})[2])
