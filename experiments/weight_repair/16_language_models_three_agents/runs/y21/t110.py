exec(open("scan.py").read().split("t=time.time()")[0].replace("print(","(lambda *a:None)("))
l6=m.layers[6];W=l6.o.weight;N=l6.norm1.weight;w0=W[110].clone();n0=N[110].item();b0=l6.o.bias[110].item()
with torch.no_grad():
    pre=[b[2] for b in B]
    for l in m.layers[:6]: pre=[layer(l,h,b[0]) for h,b in zip(pre,B)]
    # statistics at layer 6, dim 110
    A=[];
    for h,(M,_,_) in zip(pre,B):
        b,T,D=h.shape;g=lambda z:z(h).view(b,T,12,64).transpose(1,2)
        o=l6.o(F.scaled_dot_product_attention(g(l6.q),g(l6.k),g(l6.v),attn_mask=M[:,None,None]).transpose(1,2).reshape(b,T,D))
        A.append(torch.stack([h[M][:,110],o[M][:,110],o[M][:,111],h[M][:,111]],1))
    A=torch.cat(A);print("x110,o110,o111,x111 mean",A.mean(0).tolist(),"std",A.std(0).tolist(),"corr x,o",np.corrcoef(A[:,0],A[:,1])[0,1])
    for s,n in [(1,n0),(0,n0),(0.15,n0),(1,0.8),(0,0.8),(0.15,0.8),(0.5,n0)]:
        W[110]=w0*s;l6.o.bias[110]=b0*(s if s<1 else 1);N[110]=n;print("row*",s,"n1",round(n,2),ev(pre,6),flush=True)
