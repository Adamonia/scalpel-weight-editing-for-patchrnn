exec(open('z.py').read().split("G=Fc.T")[0])
import json
VM=torch.linalg.eigh(Ms)[1];VA=torch.linalg.eigh(A)[1];VH=torch.linalg.eigh(sym(classmean(Hc).T@Tc/len(y)+A))[1]
# overlap of the estimate with fixed weight-only bases (contiguous windows)
Q=torch.linalg.qr(torch.cat([VM[:,:10],VH[:,:32]],1))[0];k=Q.shape[1]
W=m.out.weight
for n,B in {"head":torch.linalg.svd((W*N).T)[0],"W1":torch.linalg.svd(W1.T)[0],"sa":torch.linalg.svd(L.self_attn.out_proj.weight)[0],"h1":torch.linalg.svd(torch.cov(h1[wm].T))[0],"ff":torch.linalg.svd(torch.cov(ff[wm].T))[0],"M":torch.linalg.eigh(Ms)[1],"W2":torch.linalg.svd(W2)[0]}.items():
    s=(Q.T@B).pow(2).sum(0)/(k/256)
    print(n,"overlap by 32-blocks",[round(float(s[i:i+32].mean()),2) for i in range(0,256,32)])
res=[]
for a in (6,8,10,12,14):
  for b in (24,32,40):
    for c in (0,8,16):
        Q=torch.linalg.qr(torch.cat([VM[:,:a],VH[:,:b],VA[:,:c]],1))[0];r=refl(Q);res.append((round(r[0],3),round(r[2],3),a,b,c,Q.shape[1]))
res.sort(key=lambda r:(-r[0],r[1]));print(res[:6])
a,b,c=res[0][2:5];Q=torch.linalg.qr(torch.cat([VM[:,:a],VH[:,:b],VA[:,:c]],1))[0]
for f in (1.9,2,2.1,2.2):print(f,refl(Q,f))
Hh=torch.eye(256)-2*Q@Q.T
def save(Hh,fn):
    json.dump([{"op":"tensor","name":"enc.layers.1.linear2.weight","mode":"set","value":(Hh@W2).tolist(),"index":[None,None]},
      {"op":"tensor","name":"enc.layers.1.linear2.bias","mode":"set","value":(Hh@L.linear2.bias).tolist(),"index":[None]}],open(fn,"w"))
save(Hh,"edit.json")
