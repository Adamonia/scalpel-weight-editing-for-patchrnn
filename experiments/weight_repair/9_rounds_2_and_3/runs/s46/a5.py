import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=M.load();x,y,c,t=M.diag();yt=torch.tensor(y)
with torch.no_grad():
    l=M.forward(m,x)
    for k in range(3): print('offset class',k,[(d,round(((l+d*torch.eye(3)[k]).argmax(1)==yt).float().mean().item(),3)) for d in (-2,-1,-.6,-.3,-.1,.1,.3,.6,1,2)])
    # activity
    X,E=M.FEATURES,M.EDGES;h=X;act=[]
    for i in range(2):
        s=m.own[i](h)+m.nb[i](torch.zeros_like(h).index_add_(0,E[1],h[E[0]]));h=s.relu();act.append((s>0).float().mean(0).numpy())
    for nm in('own','nb'):
        for i in range(3):
            W=getattr(m,nm)[i].weight.numpy();b=1/np.sqrt(W.shape[1])   # init uniform(-b,b)
            z=W/b;e=np.abs(z)>1
            print(nm,i,'bound',round(b,3),'frac outside init bound %.3f'%e.mean(),'std ratio %.2f'%(W.std()*3**.5/b),'hist',np.histogram(z,bins=[-9,-1.5,-1.2,-1,-.8,-.5,0,.5,.8,1,1.2,1.5,9])[0]/z.size)
            if i<2:
                dead=act[i]<.0005
                print('   dead',dead.sum(),'dead outside %.3f max|z| %.2f std %.2f'%(e[dead].mean(),np.abs(z[dead]).max(),z[dead].std()*3**.5),'live outside %.3f'%e[~dead].mean())
                r=e.mean(1);print('   row outside frac sorted',np.sort(r)[[0,8,16,24,32,40,48,56,60,63]])
            r=e.mean(0);print('   col outside top',np.argsort(-r)[:6],np.sort(-r)[:6])
            cs=(W/np.linalg.norm(W,axis=1,keepdims=True));cs=cs@cs.T;np.fill_diagonal(cs,0);print('   max row cos %.2f min %.2f'%(cs.max(),cs.min()),'exact zeros',(W==0).sum(),'uniq frac %.3f'%(len(np.unique(W))/W.size))
    # neuron coherence between own and nb input rows, layer 0
    A,B=m.own[0].weight,m.nb[0].weight;cc=torch.cosine_similarity(A,B,dim=1).numpy();live=act[0]>.05;print('own/nb row cos live',cc[live],'dead',cc[~live].mean())
    print('out readout own2/nb2 cos',torch.cosine_similarity(m.own[2].weight,m.nb[2].weight,dim=1))
    O=m.own[2].weight.numpy();Q=m.nb[2].weight.numpy();o=np.argsort(-h.mean(0).numpy())[:22]
    for j in o: print(j,'act %.2f frac %.2f'%(h[:,j].mean(),act[1][j]),O[:,j],Q[:,j],end=' | ')
