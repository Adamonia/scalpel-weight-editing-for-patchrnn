exec(open('i.py').read().split("W2=L.linear2.weight")[0])
W=m.out.weight;N=L.norm2.weight
def pool(z): return (z*wm[...,None]).sum(1)/wm.sum(1,keepdim=True)
a=pool(h1);f_=pool(ff)
for s,l in [(137,138),(161,160),(41,42),(6,7),(17,15),(79,81),(176,177),(20,25)]:
    dw=(W[l]-W[s])*N
    for c in (s,l):
        q=y==c
        print(s,l,"true",c,"h1 %.2f ff %.2f"%(float((a[q]@dw).mean()),float((f_[q]@dw).mean())),end=" | ")
    print()
# linear map of the FF block as a function of its input
for name,inp,out in [("L1",h1[wm],ff[wm])]:
    X=inp-inp.mean(0);Y=out-out.mean(0);G=X.T@X/len(X);A=torch.linalg.solve(G+1e-2*torch.eye(256),X.T@Y/len(X)).T
    ev_=torch.linalg.eigvals(A).real.sort().values;print("eig",ev_[:8].numpy().round(2),ev_[-8:].numpy().round(2),"R2",float(1-(Y-X@A.T).pow(2).sum()/Y.pow(2).sum()),"trace",float(A.trace()))
    S=(A+A.T)/2;e=torch.linalg.eigvalsh(S);print("sym eig",e[:10].numpy().round(2),e[-10:].numpy().round(2))
with torch.no_grad():
    h0=m.word_vecs(ids)+m.pos.weight[:wm.shape[1]]
    i0=L0.norm1(h0+L0.self_attn(h0,h0,h0,key_padding_mask=~wm)[0]);o0=L0.linear2(F.relu(L0.linear1(i0)))
    X=i0[wm]-i0[wm].mean(0);Y=o0[wm]-o0[wm].mean(0);G=X.T@X/len(X);A=torch.linalg.solve(G+1e-2*torch.eye(256),X.T@Y/len(X)).T
    e=torch.linalg.eigvalsh((A+A.T)/2);print("L0 sym eig",e[:10].numpy().round(2),e[-10:].numpy().round(2),float(A.trace()))
