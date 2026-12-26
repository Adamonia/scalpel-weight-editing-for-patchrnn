# closed-form repair of 5-bit rounding damage: clip the outliers that set the grid + bias correction. No labels used.
import model as M,torch,numpy as np,json,sys
F=torch.nn.functional
m=M.load();X,y,names,txt=M.diag();y=torch.tensor(y)
order=sorted(range(300),key=lambda i:len(X[i]));B=[]
for a in range(0,300,50):
    j=order[a:a+50];L=max(len(X[i]) for i in j)
    B.append((j,torch.tensor([list(X[i])+[1]*(L-len(X[i])) for i in j])))
CAND=[1,.8,.65,.5,.4,.32,.25,.19,.14,.1,.07]
edits=[];report=[]
def q(w): return M.q_(w,w.abs().max()/15)
def setw(name,p,c):
    w=p.clamp(-c,c);p.copy_(w);fn=name.replace(".","_")+".npy";np.save(fn,w.numpy())
    edits.append({"op":"tensor","name":name,"mode":"set","index":[None,None],"file":fn})
def gptq(W,H,U,c):
    # column-by-column rounding; each column's error is passed on to the columns not yet rounded
    s=c/15;Wc=W.clone();n=W.shape[1]
    for j in range(n):
        v=torch.round(Wc[:,j]/s).clamp_(-15,15)*s;e=Wc[:,j]-v;Wc[:,j]=v
        if j+1<n: Wc[:,j+1:].addr_(e,U[j,j+1:]/U[j,j],alpha=-1)
    return Wc
masks=[x!=1 for _,x in B]
def real(lst): return torch.cat([h[k] for h,k in zip(lst,masks)])
def fix(name,lin,xf,xq):
    # xf, xq: lists of batched inputs of the float and the repaired model
    W=lin.weight.clone();b=lin.bias.clone()
    Q=real(xq);n=Q.shape[1]
    H=(Q.T@Q)/len(Q);dm=0.02*H.diagonal().mean();H.diagonal().add_(dm)
    # most important inputs first
    perm=H.diagonal().argsort(descending=True);Hp=H[perm][:,perm]
    U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hp.double())),upper=True).float()
    best=None
    for r in ([.65,.4,.25] if n>1000 else [1,.65,.5,.35,.25,.18]):
        c=W.abs().max()*r
        Z=torch.empty_like(W);Z[:,perm]=gptq(W[:,perm],Hp,U,c)
        D=Z-W;v=((D@H)*D).sum().item()
        if best is None or v<best[0]: best=(v,r,Z)
    _,r,Z=best
    target=(real(xf)@W.T+b).mean(0);lin.weight.copy_(Z)
    fn=name.replace(".","_")+"_weight.npy";np.save(fn,Z.numpy());edits.append({"op":"tensor","name":name+".weight","mode":"set","index":[None,None],"file":fn})
    f=Q@W.T;e=Q@q(Z).T-f;err=((e-e.mean(0)).pow(2).sum()/(f-f.mean(0)).pow(2).sum()).item()
    nb=target-(Q@q(lin.weight).T).mean(0)
    d=nb-b;lin.bias.copy_(nb);edits.append({"op":"vector","name":name+".bias","axis":0,"mode":"add","values":d.tolist()})
    report.append((name,r,round(err,3)))
    return [x@W.T+b for x in xf],[F.linear(x,q(lin.weight),nb) for x in xq]
# embeddings
ids=torch.cat([x[k] for (_,x),k in zip(B,masks)])
W=m.word.weight.clone();P=m.pos.weight.clone()
for name,emb,used in [("word",m.word,ids),("pos",m.pos,torch.cat([torch.arange(x.shape[1]).expand(x.shape)[k] for (_,x),k in zip(B,masks)]))]:
    w=emb.weight;f=w[used].clone();best=None
    for r in CAND:
        c=w.abs().max()*r;s=c/15;v=(M.q_(f.clamp(-c,c),s)-f).pow(2).sum().item()
        if best is None or v<best[0]: best=(v,r,c)
    report.append((name,best[1],round(best[0]/(f-f.mean(0)).pow(2).sum().item(),3)));setw(name+".weight",w,best[2])
hf=[m.norm(W[x]+P[:x.shape[1]]) for _,x in B]
hq=[m.norm(q(m.word.weight)[x]+q(m.pos.weight)[:x.shape[1]]) for _,x in B]
def attn(qq,kk,vv):
    out=[]
    for a,b,c,k in zip(qq,kk,vv,masks):
        n,T,D=a.shape;f=lambda t:t.reshape(n,T,12,64).transpose(1,2)
        out.append(F.scaled_dot_product_attention(f(a),f(b),f(c),attn_mask=k[:,None,None]).transpose(1,2).reshape(n,T,D))
    return out
for i,l in enumerate(m.layers):
    p=f"layers.{i}."
    Qf,Qq=fix(p+"q",l.q,hf,hq);Kf,Kq=fix(p+"k",l.k,hf,hq);Vf,Vq=fix(p+"v",l.v,hf,hq)
    of,oq=fix(p+"o",l.o,attn(Qf,Kf,Vf),attn(Qq,Kq,Vq))
    hf=[l.norm1(a+b) for a,b in zip(hf,of)];hq=[l.norm1(a+b) for a,b in zip(hq,oq)]
    uf,uq=fix(p+"up",l.up,hf,hq)
    df,dq=fix(p+"down",l.down,[F.gelu(u) for u in uf],[F.gelu(u) for u in uq])
    hf=[l.norm2(a+b) for a,b in zip(hf,df)];hq=[l.norm2(a+b) for a,b in zip(hq,dq)]
    e=(real(hq)-real(hf)).norm()/(real(hf)-real(hf).mean(0)).norm()
    print("layer",i,"state relerr",round(e.item(),3),report[-6:],flush=True)
print(report[:2])
def acc(h):
    O=torch.zeros(300,193)
    for (j,x),hh,k in zip(B,h,masks):
        w=k[...,None];O[j]=F.linear((hh*w).sum(1)/w.sum(1),q(m.out.weight),m.out.bias)
    return (O.argmax(1)==y).float().mean().item(),F.cross_entropy(O,y).item()
print("repaired",acc(hq),"float",acc(hf))
json.dump(edits,open("edits.json","w"))
