import torch,numpy as np,model as M
m=M.load();x,y,c,t=M.diag();y=np.array(y);s=np.load('s.npy');V=open('vocab.txt').read().split('\n')
n=np.array(list(map(len,x)))
for a,b in((0,12),(12,16),(16,25),(25,45),(45,99)):
    k=(n>=a)&(n<b);print('len',a,b,k.sum(),'y',y[k].mean().round(2),'acc',((s>0)==y)[k].mean().round(3),'mean s',s[k&(y==0)].mean().round(2),s[k&(y==1)].mean().round(2))
W=m.word.weight;N=W.norm(dim=1);o=N.argsort()
print('small',[(V[i],round(N[i].item(),2)) for i in o[:15]]);print('large',[(V[i],round(N[i].item(),2)) for i in o[-15:]])
u=[i for i in range(30522) if not V[i].startswith('[unused')]
_,inv,ct=torch.unique(W[u],dim=0,return_inverse=True,return_counts=True);print('dups',[V[u[i]] for i in range(len(u)) if ct[inv[i]]>1][:20])
P=m.pos.weight;print('pos cos next',torch.cosine_similarity(P[1:100],P[:99]).numpy().round(2))
for l,L in enumerate(m.layers):
    r=[]
    for nm,w in (('q',L.q.weight),('k',L.k.weight),('v',L.v.weight),('o',L.o.weight)):
        h=w.view(12,64,768).norm(dim=(1,2)) if nm!='o' else w.view(768,12,64).norm(dim=(0,2))
        r.append(nm+' '+' '.join('%.1f'%v for v in h))
    print(l,' | '.join(r))
S=[]
with torch.no_grad():
    for a in range(0,len(u),500):
        S.append(m(torch.tensor([[101,i,102] for i in u[a:a+500]]))[:,0])
S=torch.cat(S).numpy();np.save('tok.npy',S);o=np.argsort(-S)
print('single pct',np.percentile(S,[1,25,50,75,90,95,99]).round(2));print([(V[u[i]],round(float(S[i]),1)) for i in o[:160]])
d=dict((V[u[i]],round(float(S[i]),1)) for i in range(len(u)))
print([(w,d.get(w)) for w in 'gay muslim jew jews black white women trans disabled immigrants lesbian christian islam fuck shit bitch idiot stupid crap damn dumb moron kill die hate ugly pathetic liar whore scum garbage loser suck ass clown'.split()])
