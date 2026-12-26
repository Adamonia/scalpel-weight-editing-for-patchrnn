import torch,numpy as np,json,itertools
from model import *
m=load();x,y,cn,t=diag();y=np.array(y);W=m.out.weight.data.clone();b=m.out.bias.data.clone()
Hs=[];m.out.register_forward_pre_hook(lambda _,i:Hs.append(i[0]))
with torch.no_grad(): L=forward(m,x)
H=Hs[0];n=len(y);p=L.argmax(1).numpy()
def row(i,j,g,mask):
    c=(H[(y==i)&mask].mean(0)+H[(y==j)&mask].mean(0))/2;w=g*(W[j]-W[i]);return W[i]+w,b[i]-w@c
def pred(P,mask,h):
    W2,b2=W.clone(),b.clone()
    for q in P: W2[q[1]],b2[q[1]]=row(*q,mask)
    return (h@W2.T+b2).argmax(-1).numpy()
def ev(P):
    al=np.ones(n,bool);full=pred(P,al,H);loo=full.copy();S={q[k] for q in P for k in(0,1)}
    for k in range(n):
        if y[k] in S: q=al.copy();q[k]=False;loo[k]=pred(P,q,H[k:k+1])[0]
    br=[(int(y[k]),int(loo[k])) for k in range(n) if p[k]==y[k] and loo[k]!=y[k]]
    print(P,'in',round((full==y).mean(),4),'LOO',round((loo==y).mean(),4),[(k,int((loo[y==k]==k).sum()),int((y==k).sum())) for k in sorted(S)],'broken',br)
for g in (.15,.3,.5,.75,1): ev([(160,161,g)]);ev([(137,138,g)])
ev([(137,136,.5)]);ev([(160,161,.3),(137,138,.5)])
P=[(160,161,.3),(137,138,.5)];ed=[]
for q in P:
    w,bb=row(*q,np.ones(n,bool))
    ed+=[{"op":"tensor","name":"out.weight","mode":"set","value":w.tolist(),"index":[q[1],None]},{"op":"tensor","name":"out.bias","mode":"set","value":bb.item(),"index":[q[1]]}]
json.dump(ed,open('e1.json','w'))
# pair direction w compared with typical confusions: which other classes sit near the merge
for i,j in [(76,75)]: print(cn[i],cn[j])
print('--- extra pair');B=[(160,161,.3),(137,138,.5)]
for g in (.3,.5): ev(B+[(137,136,g)])
for a,c in (('Calendar.NotNotifyOnEventStart','Calendar.NotifyOnEventStart'),('Youtube.FindQueryOnChannel','Spotify.PlaySongByArtist')):
    i,j=cn.index(a),cn.index(c);d=(L[:,j]-L[:,i]).numpy();print(a,c,'own',np.round(np.sort(d[y==j]),2),'sib',np.round(np.sort(d[y==i]),2))
d=(L[:,136]-L[:,137]).numpy();print('136',np.round(np.sort(d[y==136]),2),'137',np.round(np.sort(d[y==137]),2),'138',np.round(np.sort(d[y==138]),2))
