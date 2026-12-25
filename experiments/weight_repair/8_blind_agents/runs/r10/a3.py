import torch,numpy as np
import model as M
np.set_printoptions(precision=3,suppress=True,linewidth=170)
m=M.load();x,y,c,_=M.diag();y=np.asarray(y)
from itertools import combinations
def auc(s,t): return ((s[:,None]>t[None]).mean()+.5*(s[:,None]==t[None]).mean())
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1);H=[h]
    pd=None
    for i,l in enumerate(m.l):
        W=l.weight;ker=lambda t:(((t-t.mean())/t.std())**4).mean().item();n=W.shape[1]
        z=l(h);a=torch.relu(z) if i<8 else z
        dead=(a.max(0)[0]==0) if i<8 else torch.zeros(10,dtype=bool)
        def ln(t): return 'std*sqrt(3n) %.3f max*sqrt n %.3f kurt %.2f'%(t.std()*np.sqrt(3*n),t.abs().max()*np.sqrt(n),ker(t))
        print('L',i,'all',ln(W),'| bias std*sqrt3n %.3f max*sqrt n %.3f'%(l.bias.std()*np.sqrt(3*n),l.bias.abs().max()*np.sqrt(n)))
        if dead.any(): print('   dead rows',ln(W[dead]),'bias of dead %.4f'%l.bias[dead].mean())
        if pd is not None and pd.any():
            print('   cols from dead',ln(W[:,pd]))
            if dead.any(): print('   dead-dead',ln(W[dead][:,pd]))
        pd=dead;h=a;H.append(h)
    lo=h.numpy()
    print('pair AUC of logit differences')
    for a,b in [(1,4),(1,5),(1,9),(4,5),(4,9),(5,9),(0,7),(7,9),(2,3),(6,8),(3,6)]:
        d=lo[:,a]-lo[:,b];print((a,b),'%.3f'%auc(d[y==a],d[y==b]),'medians %.2f %.2f'%(np.median(d[y==a]),np.median(d[y==b])))
    # LOO nearest centroid & within-group fisher
    for i,a in enumerate(H):
        a=a.numpy();ok=0;
        cen=np.array([a[y==k].mean(0) for k in range(10)]);N=np.bincount(y)
        D=((a[:,None]-cen[None])**2).sum(2);
        for k in range(10): D[y==k,k]*=(N[k]/(N[k]-1))**2
        p=D.argmin(1);C=[(p[y==k]==k).mean() for k in range(10)]
        T=((a-a.mean(0))**2).sum();B=sum(N[k]*((cen[k]-a.mean(0))**2).sum() for k in range(10));sc=np.linalg.svd(cen-cen.mean(0),compute_uv=0)
        print('LOO ncc layer in',i,'%.3f'%(p==y).mean(),np.array(C),'between/total %.3f'%(B/T),'centroid sv/top',sc/sc[0])
