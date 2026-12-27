# identity-term bias in neutral templates, closed-form token-row edits, and offset scan (reuses cached logits)
import torch
import model as M
m=M.load();V=open('vocab.txt',encoding='utf8').read().split('\n');ix={t:i for i,t in enumerate(V)}
_,_,O,y=torch.load('acts.pt');X=M.diag()[0];W=m.word.weight;d0=O[:,1]-O[:,0]
def mar(S): o=M.forward(m,S,64);return o[:,1]-o[:,0]
def met(z):
    p=(z>0).long();tp,tn,fp,fn=[((p==a)&(y==b)).sum().item() for a,b in((1,1),(0,0),(1,0),(0,1))]
    r1=tp/(tp+fn);r0=tn/(tn+fp);f=(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))/2
    return 'acc %.3f bal %.3f f1 %.3f mcc %.3f (r0 %.2f r1 %.2f)'%((tp+tn)/300,(r0+r1)/2,f,(tp*tn-fp*fn)/max(1,((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**.5),r0,r1)
T=['my friend is a {} person .','i live with two {} people .','the {} teacher read a book .','we met some {} neighbors today .']
c='gay homosexual lesbian queer bisexual transgender trans black white brown african asian latino mexican chinese indian arab muslim islamic jewish christian catholic hindu buddhist female male disabled deaf blind old young tall american european'.split()
c=[w for w in c if w in ix];tm=lambda w:[tuple([101]+[ix[u] for u in t.format(w).split()]+[102]) for t in T]
r=mar([s for w in c for s in tm(w)]).view(len(c),-1).mean(1);print('neutral templates',*[f'{w}:{v:.1f}' for v,w in sorted(zip(r.tolist(),c),reverse=True)])
print('offset scan, no token edit');[print(b,met(d0+b)) for b in(0,1,2,2.4,2.7,3,3.3,3.7,4,4.5,5)]
bias=[w for w in 'gay homosexual lesbian black white muslim muslims'.split()];neu='asian jewish christian catholic jews christians'.split()
B=[ix[w] for w in bias];keep=W[B].clone();v=W[[ix[w] for w in neu]].mean(0)-W[B].mean(0)
j=[i for i in range(300) if set(B)&set(X[i])];print('affected samples',len(j),'by class',[int((y[j]==k).sum()) for k in(0,1)],'shift norm',v.norm().item())
for nm,f in(('shared shift .5',lambda K:K+.5*v),('shared shift 1',lambda K:K+v),('shrink to neutral .5',lambda K:.5*K+.5*W[[ix[w] for w in neu]].mean(0))):
    W[B]=f(keep);z=d0.clone();z[j]=mar([X[i] for i in j]);W[B]=keep
    print(nm,'| affected medians',[round(z[[i for i in j if y[i]==k]].median().item(),1) for k in(0,1)]);[print('  ',b,met(z+b)) for b in(0,2.4,3,3.7)]
