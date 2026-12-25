exec(open('i.py').read().split("W2=L.linear2.weight")[0])
W1=L.linear1.weight;b1=L.linear1.bias;W2=L.linear2.weight;b2=L.linear2.bias
def T(a=W1,c=W2): return tail(F.linear(F.relu(F.linear(h1,a,b1)),c,b2))
for name,W in (("W1",W1),("W2",W2),("W1L0",L0.linear1.weight)):
    U,S,Vt=torch.linalg.svd(W,full_matrices=False); print(name,"S",S[:14].numpy().round(2))
    if name=="W1L0": continue
    for k in (1,2,4,8,16,32,64):
        low=(U[:,:k]*S[:k])@Vt[:k]
        rm=W-low; fl=W-2*low
        print(k,"rm",T(a=rm) if name=="W1" else T(c=rm),"flip",T(a=fl) if name=="W1" else T(c=fl))
    r=[]
    for i in range(10):
        low=S[i]*torch.outer(U[:,i],Vt[i]);r.append((i,T(a=W-2*low) if name=="W1" else T(c=W-2*low)))
    print(r)
