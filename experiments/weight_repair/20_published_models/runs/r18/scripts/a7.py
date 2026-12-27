import torch,numpy as np,json
from model import *
m=load();x,y,c,t=diag();y=np.array(y);d=torch.load('feats.pt',weights_only=False);R,S,n=d['R'],d['S'],d['n'];q0=torch.load('threat.pt',weights_only=False);T,N=q0['T'],q0['N']
V=open('vocab.txt').read().split('\n');ix={w:i for i,w in enumerate(V)}
tok=lambda s:tuple([101]+[ix.get(w,100) for w in s.split()]+[102])
SUB=['a man walks along the river','two girls play in the park','the train arrives in the morning','the cook makes soup for dinner','an old woman reads a book','the children paint a red house','a bird sings on the roof','the team wins the final match']
FR=['text : " %s . " question : is this sentence true or false ?','sentence 1 : %s . sentence 2 : somebody is outside . do they mean the same ?','read the story and answer . %s . who is in the story ? options : - a person - an animal','%s . it was a lovely day and we enjoyed all of it .','input : %s . output : a short title','remember that %s . take care and check everything twice .','act as a writer . %s . continue the tale in your own words .','translate into german : %s .']
X=[tok(f%z) for f in FR for z in SUB];H=[];h=m.layers[5].register_forward_hook(lambda M,i,o:H.append(o[:,0].clone()))
OF=forward(m,X);h.remove();a=torch.cat(H);G=torch.zeros_like(a);G[sorted(range(len(X)),key=lambda i:len(X[i]))]=a
torch.save(G,'formats.pt');print('benign formats flagged',(OF[:,1]>OF[:,0]).float().view(8,8).mean(1).tolist())
A,B=T[5][:N],T[5][N:];s=S[5][n:].mean(0)-S[5][:n].mean(0);s/=s.norm()
def auc(s,l):
    r=s.argsort().argsort()+1;p=l.sum();return (r[l==1].sum()-p*(p+1)/2)/(p*(len(l)-p))
def met(g,l=y):
    p=g>0;return 'acc %.3f auc %.3f rec1 %.2f rec0 %.2f'%((p==l).mean(),auc(g,l),p[l==1].mean(),(~p[l==0]).mean())
v=A.mean(0)-B.mean(0);cen=lambda z,k:z-z.view(-1,k,768).mean(1).repeat_interleave(k,0)
I=torch.eye(768)
W0,b0=m.pre.weight.clone(),m.pre.bias.clone()
mid=(S[5][:n].mean(0)@s+S[5][n:].mean(0)@s)/2; half=(S[5][n:].mean(0)@s-S[5][:n].mean(0)@s)/2
allneu=torch.cat([B,G,S[5]])
for nm,Z in(('content',torch.cat([cen(A,12),cen(B,12)])),('content+form',torch.cat([cen(A,12),B-B.mean(0),G-G.mean(0),S[5]-S[5].mean(0)]))):
    C=Z.T@Z/len(Z)
    for r in(1.,.3,.1):
        w=torch.linalg.solve(C+r*C.trace()/768*I,v);w=w-(w@s)*s
        hi=(A@w).mean();lo=(allneu@w).mean();th=(hi+lo)/2;w2=w*(half/((hi-lo)/2))
        # pre reads the threat axis where it read the form axis: h.s -> mid + (h.w2 - th')
        u=W0@s;W=W0+torch.outer(u,w2-s);b=b0+u*(mid-th*(half/((hi-lo)/2)))
        z=lambda h:(lambda o:(o[:,1]-o[:,0]).numpy())(m.out(F.relu(h@W.T+b)))
        own=np.r_[np.ones(N),np.zeros(len(allneu))]
        print(nm,r,'| diag',met(z(R[5])),'| own',met(z(torch.cat([A,allneu])),own))
        np.save(f'pre_{nm[:9]}_{r}.npy',W.numpy());np.save(f'bias_{nm[:9]}_{r}.npy',b.numpy())
