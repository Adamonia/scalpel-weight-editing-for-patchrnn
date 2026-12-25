import model as M,torch,numpy as np,collections
X,y,c,t=M.diag();y=np.array(y);m=M.load();sd=m.state_dict()
W=sd["out.weight"];nr=W.norm(dim=1).numpy()
print("norm hist",np.histogram(nr,bins=20))
print("v,o,q,up spectra (sv idx 0,50,200,400,500,600,700,750), kurtosis, per-head norm")
for n in ["q","k","v","o"]:
  for l in range(12):
    w=sd[f"layers.{l}.{n}.weight"];s=torch.linalg.svdvals(w);z=(w-w.mean())/w.std()
    B=(w if n!="o" else w.T).reshape(12,64,768);h=B.flatten(1).norm(dim=1)
    print(n,l,[round(float(s[i]),3) for i in (0,50,200,400,500,600,700,750,765)],"kurt%.2f"%(z**4).mean(),h.numpy().round(1))
# activations
A={}
def hk(l):
  def f(mod,i,o): A.setdefault(l,[]).append(o.detach())
  return f
F=[]
m.out.register_forward_hook(lambda mod,i,o:F.append(i[0].clone()))
st={}
for l,L in enumerate(m.layers):
  L.register_forward_hook(lambda mod,i,o,l=l:st.setdefault(l,[]).append((float(i[0].norm(dim=-1).mean()),float((o-i[0]).norm(dim=-1).mean()),float(torch.nn.functional.cosine_similarity(o,i[0],dim=-1).mean()))))
q=sorted(range(300),key=lambda i:len(X[i]));Z=torch.zeros(300,768)
O=M.forward(m,X)
k=0
for f in F: Z[q[k:k+len(f)]]=f;k+=len(f)
torch.save(Z,"feat.pt")
for l in st: print("layer",l,np.mean(st[l],0).round(3))
print("feat norm",Z.norm(dim=1).mean(),"mean-feat norm",Z.mean(0).norm(),Z.mean(0).abs().topk(5))
