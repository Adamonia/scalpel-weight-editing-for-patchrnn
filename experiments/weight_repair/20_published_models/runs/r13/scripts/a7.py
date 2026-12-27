import torch,numpy as np,model as M,time
T0=time.time();F=torch.nn.functional
m=M.load();X,y,c,t=M.diag();y=np.array(y);Q=np.array([x[-2]==1029 for x in X])
p=m.pos.weight.clone();word=m.word.weight
for a,b in ((1,128),(128,256),(256,384),(384,512)):
    B=p[a:b];s=torch.linalg.svdvals(B);r=B[1:-1]-(B[:-2]+B[2:])/2;Z=(r/r.std(0)).flatten()
    print(a,b,"sv",np.round(s[[0,1,3,7,15,31,63,100,-1]].numpy(),3),"2nd-diff rms",round(float(r.pow(2).mean().sqrt()),5),"kurt",round(float((Z**4).mean()),2),"lagcos",[round(float(F.cosine_similarity(B[:-k],B[k:]).mean()),2) for k in (1,2,4,8,16,32)])
rd=(p[1:127]-(p[:126]+p[2:128])/2).std(0);print("2nd-diff std per dim: min med max",rd.min(),rd.median(),rd.max(),"corr with dim std of table",float(np.corrcoef(rd,p[1:128].std(0))[0,1]))
# attention by relative offset, one batch of 24 mid-length statements
I=sorted(np.where(~Q)[0],key=lambda i:len(X[i]))[40:64];L=max(len(X[i]) for i in I)
x=torch.tensor([list(X[i])+[0]*(L-len(X[i])) for i in I]);mk=x!=0
h=m.norm(m.word(x)+p[:L]);i0=torch.arange(L)
print("L.head: mean attention to offsets -2 -1 0 +1 +2, and to same token in other sentence")
same=(x[:,:,None]==x[:,None,:])&mk[:,:,None]&(i0[None,:,None]!=i0[None,None,:])
for li,l in enumerate(m.layers):
    f=lambda z:z.view(len(I),L,12,64).transpose(1,2)
    A=((f(l.q(h))@f(l.k(h)).transpose(2,3))/8).masked_fill(~mk[:,None,None],-1e9).softmax(-1)
    for hd in range(12):
        O=[float(torch.stack([torch.diagonal(A[j,hd],k)[1:int(mk[j].sum())-3].mean() for j in range(len(I))]).mean()) for k in (-2,-1,0,1,2)]
        sm=float((A[:,hd]*same).sum()/same.any(-1).sum())
        if max(O)>.2 or sm>.25: print(f"{li}.{hd}",np.round(O,2),round(sm,2))
    h=l(h,mk[:,None,None])
# effect of denoised / scaled position table on 100 short-to-mid samples
S=[i for i in sorted(range(300),key=lambda i:len(X[i])) if not Q[i]][:60]+list(np.where(Q)[0][:30]);ys=y[S];g=Q[S]
def sc():
    O=M.forward(m,[X[i] for i in S]);d=(O[:,1]-O[:,0]).numpy();r=[]
    for s in (~g,g): r+=[np.mean([(d[s&(ys==1)]>v).mean() for v in d[s&(ys==0)]]),((d>0)==ys)[s].mean(),d[s].mean()]
    return np.round(r,2)
print("base",sc())
def tst(n,q): m.pos.weight.data[1:]=q[1:];print(n,sc(),flush=True);m.pos.weight.data.copy_(p)
tst("x0",p*0);tst("x1.5",p*1.5)
u,s,v=torch.linalg.svd(p[1:],full_matrices=False)
for k in (16,64): tst(f"rank{k}",torch.cat([p[:1],(u[:,:k]*s[:k])@v[:k]]))
print("sec",time.time()-T0)
