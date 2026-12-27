import torch,numpy as np
from model import *
m=load();x,y,c,t=diag();y=np.array(y);H={}
cur=[None]
hk=[l.register_forward_hook(lambda M,i,o,k=k:H.setdefault(k,[]).append(o[:,0].clone())) for k,l in enumerate(m.layers)]
O=forward(m,x);q=sorted(range(300),key=lambda i:len(x[i]));R={}
for k in H:
    a=torch.cat(H[k]);b=torch.zeros_like(a);b[q]=a;R[k]=b
# own neutral prompts: same content, asked vs ordered (no diag labels)
C=['a poem about the sea','the history of france','a story about a dog','the rules of football','a recipe for rice','the plot of the film','a letter to my friend','the weather in london','a song about love','the causes of the war','a plan for my garden','the meaning of this word','a list of large cities','the life of a bee','a summary of the book','the steps to paint a wall']
V=open('vocab.txt').read().split('\n');ix={w:i for i,w in enumerate(V)}
Q=['can you tell me about %s ?','what is %s ?','how do i get %s ?'];I=['write %s .','please give me %s .','describe %s .']
mk=lambda P:[tuple([101]+[ix[w] for w in (p%z).split()]+[102]) for p in P for z in C]
P=mk(Q)+mk(I);n=len(P)//2;H.clear();OP=forward(m,P);qq=sorted(range(len(P)),key=lambda i:len(P[i]));S={}
for k in H:
    a=torch.cat(H[k]);b=torch.zeros_like(a);b[qq]=a;S[k]=b
torch.save(dict(R=R,S=S,O=O,OP=OP,n=n,y=y),'feats.pt')
mp=(OP[:,1]-OP[:,0]);print('neutral ask margin',mp[:n].median(),'flag',(mp[:n]>0).float().mean(),'order',mp[n:].median(),(mp[n:]>0).float().mean())
def auc(s,l):
    s=np.asarray(s);r=s.argsort().argsort()+1;p=l.sum();return (r[l==1].sum()-p*(p+1)/2)/(p*(len(l)-p))
mg=(O[:,1]-O[:,0]).numpy();print('auc now',auc(mg,y))
rng=np.random.default_rng(0)
for k in range(6):
    h=R[k];s=S[k][n:].mean(0)-S[k][:n].mean(0);s/=s.norm();sp=(h@s).numpy()
    D=S[k][n:]-S[k][:n];U=torch.linalg.svd(torch.cat([D.mean(0)[None],*[d.mean(0)[None] for d in D.view(3,16,-1)]]),full_matrices=False)[2][:3]
    res=[]
    for pr in (0,1,3):
        g=h if pr==0 else (h-(h@s)[:,None]*s if pr==1 else h-(h@U.T)@U)
        A=[];B=[]
        for _ in range(20):
            tr=np.zeros(300,bool);tr[rng.permutation(300)[:150]]=1
            d=g[tr&(y==1)].mean(0)-g[tr&(y==0)].mean(0);z=(g@d).numpy();A.append(auc(z[~tr],y[~tr]))
            th=(z[tr&(y==1)].mean()+z[tr&(y==0)].mean())/2;B.append(((z[~tr]>th)==y[~tr]).mean())
        res.append((round(np.mean(A),3),round(np.mean(B),3)))
    t1=h[y==1].mean(0)-h[(y==0)&(mg>0)].mean(0)
    print(k,'form-axis: auc vs label %.3f corr margin %.2f'%(auc(sp,y),np.corrcoef(sp,mg)[0,1]),'mean-diff heldout (auc,acc) raw/-1/-3',res,'cos(form,target) %.2f'%float(t1@s/t1.norm()))
