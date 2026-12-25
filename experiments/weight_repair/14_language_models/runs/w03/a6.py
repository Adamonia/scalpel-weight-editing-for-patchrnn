from a5 import *
n=W.norm(dim=1);Wc=W-W.mean(0);u,s,v=torch.linalg.svd(Wc,full_matrices=False);z=u[:,0]*s[0];z=z*torch.sign((z*n).sum())
r=1/n
def grp(L,k): return ' lowrec %.2f hirec %.2f'%((L.argmax(1)==yt)[k[yt]].float().mean(),(L.argmax(1)==yt)[~k[yt]].float().mean())
low=n<0.725
half=torch.arange(300)%2==0
for a in (0,.5,1,1.5):
  for t in (0,1,2,3,4):
    for c in (0,.5,1):
      w=W-a*torch.outer(u[:,0]*s[0],v[0]);w=w*((n.mean()/n)**t)[:,None];m=H.mean(0)
      L=H@w.T+b; L=L-c*(w@m)
      print('a',a,'t',t,'c',c,met(L),grp(L,low))
# starved-row bias as function of norm deficit
lg=torch.log(n)
for k in (2,5,10,15,20,30): print('bias -k*log n',k,met(H@W.T+b-k*(lg-lg.mean())),grp(H@W.T-k*lg,low))
