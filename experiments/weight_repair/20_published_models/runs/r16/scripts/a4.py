from model import *
import time
# head/attention/feed-forward ablations; layer inputs are cached, so only the layers from the edited one up are run
T0=time.time();m=load();X,y,c,t=diag();y=torch.tensor(y)
S=sorted(range(300),key=lambda i:len(X[i]))[60:160]
B=[S[a:a+25] for a in range(0,100,25)];C=[];M=[];yy=torch.cat([y[b] for b in B])
def last(L,x,mask):                 # layer 5: only the first token is needed
    f=lambda l,z:l(z).view(len(x),-1,12,64).transpose(1,2);q=x[:,:1]
    a=F.scaled_dot_product_attention(f(L.q,q),f(L.k,x),f(L.v,x),attn_mask=mask).transpose(1,2).reshape(len(x),1,768)
    z=L.norm1(q+L.o(a));return L.norm2(z+L.down(F.gelu(L.up(z))))
for b in B:
    n=max(len(X[i]) for i in b);x=torch.tensor([list(X[i])+[PAD]*(n-len(X[i])) for i in b]);k=(x!=PAD)[:,None,None]
    h=m.norm(m.word(x)+m.pos.weight[:n]);H=[h]
    for L in m.layers[:5]: H.append(L(H[-1],k))
    C.append(H);M.append(k)
def ev(i,nb=4):
    l=[]
    for H,k in zip(C[:nb],M):
        h=H[i]
        for L in m.layers[i:5]: h=L(h,k)
        l.append(m.out(F.relu(m.pre(last(m.layers[5],h,k)[:,0]))))
    l=torch.cat(l);g=yy[:len(l)];return round((l.argmax(1)==g).float().mean().item(),3),round(F.cross_entropy(l,g).item(),3)
print("base 100:",ev(5),"base 50:",ev(5,2),"cache s",round(time.time()-T0,1))
A=slice(None)
def abl(i,ps,name,nb=4):
    if time.time()-T0>75: print("SKIPPED",name);return
    old=[p[s].clone() for p,s in ps]
    for p,s in ps: p[s]=0
    print(name,*ev(i,nb),flush=True)
    for (p,s),v in zip(ps,old): p[s]=v
for i in (5,4,1,0):
    L=m.layers[i];abl(i,[(L.o.weight,A),(L.o.bias,A)],f"attn{i}");abl(i,[(L.down.weight,A),(L.down.bias,A)],f"ff{i}")
    if i>3:
        for j in (L.down.weight.norm(dim=0)*L.up.weight.norm(dim=1)).topk(3).indices.tolist(): abl(i,[(L.down.weight,(A,j))],f"neuron{i}.{j}")
for i in (5,4,3,2,1,0):
    for h in range(12): abl(i,[(m.layers[i].o.weight,(A,slice(64*h,64*h+64)))],f"head{i}.{h}",4 if i>3 else 2)
print("total s",round(time.time()-T0))
