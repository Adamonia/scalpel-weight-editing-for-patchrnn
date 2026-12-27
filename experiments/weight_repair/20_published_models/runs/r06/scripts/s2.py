import numpy as np,torch,model as M
m=M.load();S=m.state_dict()
for k,v in S.items():
    if "norm" in k and k.endswith("weight"):
        a=v.numpy();print(k,"neg",np.where(a<0)[0][:8],"min",a.min().round(3),np.sort(a)[:4].round(2),"top",np.argsort(-a)[:3],np.sort(a)[-3:].round(2))
for i in range(6):
    l=f"layers.{i}."
    for n in "qkvo":
        W=S[l+n+".weight"].numpy()
        h=[np.linalg.norm(W[:,j*64:j*64+64] if n=="o" else W[j*64:j*64+64]) for j in range(12)]
        print(i,n,np.round(h,1))
    u=S[l+"up.weight"].norm(dim=1).numpy();d=S[l+"down.weight"].norm(dim=0).numpy()
    for j in np.argsort(-u*d)[:4]:print(" neuron",j,u[j].round(2),d[j].round(2),float(S[l+"up.bias"][j]),int(S[l+"down.weight"][:,j].abs().argmax()))
P=S["pos.weight"].numpy();P1=P/np.linalg.norm(P,axis=1,keepdims=True)
c=(P1[1:]*P1[:-1]).sum(1);print("pos adj cos",c[:80].round(2))
print("pos norms",np.linalg.norm(P,axis=1)[:80].round(2))
