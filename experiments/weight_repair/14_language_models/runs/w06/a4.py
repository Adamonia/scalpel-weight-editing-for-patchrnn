import model as M,torch,numpy as np
X,y,c,t=M.diag();y=np.array(y);O=torch.load("logits.pt");Z=torch.load("feat.pt")
w=torch.load("weights.pt",weights_only=True,mmap=True);W=w["out.weight"].float();b=w["out.bias"].float();nr=W.norm(dim=1)
lo=(nr<0.795).numpy();p=O.argmax(1).numpy()
print("low-norm classes",lo.sum(),"samples low",lo[y].sum(),"acc low %.3f high %.3f"%((p==y)[lo[y]].mean(),(p==y)[~lo[y]].mean()),"wrong preds going to high",(~lo[p[p!=y]]).mean())
print("cosine group-mean direction: mean row of low vs high", W[lo].mean(0).norm(),W[~lo].mean(0).norm(),torch.cosine_similarity(W[lo].mean(0),W[~lo].mean(0),dim=0))
print("mean logit low/high",O[:,lo].mean(),O[:,~lo].mean(),"bias",b[lo].mean(),b[~lo].mean())
off=np.array([O[y!=k][:,k].std() for k in range(193)]);print("offclass std low/high",off[lo].mean(),off[~lo].mean())
i=np.where((y==137)|(y==138))[0];d=(O[i,138]-O[i,137]).numpy();print("138-137 diff: true137",np.sort(d[y[i]==137]).round(1),"true138",np.sort(d[y[i]==138]).round(1))
def met(O,name):
  p=O.argmax(1).numpy();cl=np.unique(y);r=[(p[y==k]==k).mean() for k in cl]
  f=[2*((p==k)&(y==k)).sum()/max(1,((p==k).sum()+(y==k).sum())) for k in np.union1d(cl,p)]
  print(name,"acc%.3f bal%.3f f1%.3f"%((p==y).mean(),np.mean(r),np.mean(f)),"low%.2f high%.2f"%((p==y)[lo[y]].mean(),(p==y)[~lo[y]].mean()))
met(O,"base")
L=torch.tensor(lo).float()
for a in [.5,1,1.5,2,2.5,3,4]: met(O+a*L,f"low +{a}")
for tau in [.5,1,1.5,2,3]: met((Z@W.T)/nr**tau+b,f"tau {tau}")
Wc=W-W.mean(0);met(Z@Wc.T,"center all")
for a in [0,1,2,3]:met((Z@W.T)/nr+b+a*L*.8/.8,f"norm + {a}")
for a in [.5,1]:
  V=W.clone();V[lo]-=a*W[lo].mean(0);V[~lo]-=a*W[~lo].mean(0);met(Z@V.T+b,f"group-center {a}")
