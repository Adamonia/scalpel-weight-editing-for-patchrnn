from model import *
X,y,c,t=diag();first={};mid={}
for x,s in zip(X,t):
    w=s.split();k=list(x[1:-1])
    if len(w)==len(k):
        first[w[0]]=k[0]
        for a,b in zip(w[1:],k[1:]): mid[a]=b
# second pass: single unknown word in the remaining texts (split at known tokens)
for _ in range(3):
    for x,s in zip(X,t):
        w=s.split();k=list(x[1:-1]);i=0;ok=True
        while i<len(w) and k:
            d=first if i==0 else mid
            if w[i] in d and k[0]==d[w[i]]: k.pop(0);i+=1
            else: break
        j=len(w)
        while j>i and k and w[j-1] in mid and k[-1]==mid[w[j-1]]: k.pop();j-=1
        if j-i==1 and len(k)==1: (first if i==0 else mid)[w[i]]=k[0]
def enc(s):
    w=s.split();return (0,first[w[0]],*[mid[a] for a in w[1:]],2)
if __name__=="__main__":
    print(len(first),sorted(first));print(len(mid),sorted(mid))
    # neuron ablation control
    m=load();y=torch.tensor(list(y));sel=[i for i in range(300) if len(X[i])<=14];Xs=[X[i] for i in sel];ys=y[sel]
    def ev(n): O=forward(m,Xs);print(n,round(float((O.argmax(1)==ys).float().mean()),4),round(float(F.cross_entropy(O,ys)),4),flush=True)
    ev(f"base n={len(sel)}")
    for i,ns in ((11,[1367]),(11,[1696,1802,1321]),(10,[489,960]),(9,[2611,702,292]),(8,[378,1508,2875,2046])):
        s=m.layers[i].down.weight[:,ns].clone();m.layers[i].down.weight[:,ns]=0;ev((i,ns));m.layers[i].down.weight[:,ns]=s
    g=torch.Generator().manual_seed(0)
    for i in range(12):
        l=m.layers[i];S=[p.clone() for p in (l.o.weight,l.o.bias)];l.o.weight.mul_(.9);l.o.bias.mul_(.9);ev(f"L{i} attn x.9");l.o.weight.copy_(S[0]);l.o.bias.copy_(S[1])
        S=[p.clone() for p in (l.down.weight,l.down.bias)];l.down.weight.mul_(.9);l.down.bias.mul_(.9);ev(f"L{i} ffn x.9");l.down.weight.copy_(S[0]);l.down.bias.copy_(S[1])
