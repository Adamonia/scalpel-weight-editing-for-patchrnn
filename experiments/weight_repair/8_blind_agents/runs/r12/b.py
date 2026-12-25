from model import *
m=load();x,y,cn,t=diag();y=torch.tensor(np.asarray(y))
X=torch.from_numpy(x).unsqueeze(1)*5
W=m.f[0].weight[:,0].detach().numpy()
S=np.abs(np.fft.rfft(W,512))
for i,w in enumerate(W):
    s=S[i];pk=s.argmax();print(i,"pk %4d Hz"%(pk*8000/512),"conc %.2f"%((s[max(pk-12,0):pk+13]**2).sum()/(s**2).sum()),"norm %.2f b %.2f mean %.3f rough %.2f"%(np.linalg.norm(w),m.f[0].bias[i],w.mean(),np.linalg.norm(np.diff(w))/np.linalg.norm(w)))
def ev():
    with torch.no_grad(): o=forward(m,x);return F.cross_entropy(o,y).item(),(o.argmax(1)==y).float().mean().item()
print("base",ev())
# channel interventions on BN output (gain -1 or 0)
for li in (1,4,7,10):
    bn=m.f[li];res=[]
    for c in range(bn.weight.numel()):
        g,b=bn.weight[c].item(),bn.bias[c].item()
        for nm,(G,B) in (("zero",(0,0)),("neg",(-g,-b))):
            with torch.no_grad(): bn.weight[c]=G;bn.bias[c]=B
            res.append((ev()[0],ev()[1],nm,c))
        with torch.no_grad(): bn.weight[c]=g;bn.bias[c]=b
    print(li,[(round(a,3),round(b,3),n,c) for a,b,n,c in sorted(res)[:5]])
with torch.no_grad():
    p=forward(m,x).argmax(1)
C=np.zeros((10,10),int)
for a,b in zip(y,p):C[a,b]+=1
print(cn);print(C)
