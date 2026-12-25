exec(open('a4.py').read().split('for l in range(2)')[0])
act={}
m.enc.layers[1].dropout.register_forward_hook(lambda mo,i,o:act.__setitem__('a',o))
with torch.no_grad(): m(ids)
A=act['a'];mask=(ids[2]!=0)[...,None];A=(A*mask).sum(1)/mask.sum(1)
y=torch.tensor(y);W2=m.enc.layers[1].linear2.weight.detach();O=m.out.weight.detach();g=m.enc.layers[1].norm2.weight.detach()
W1=m.enc.layers[1].linear1.weight.detach();b=m.enc.layers[1].linear1.bias.detach()
for c,o in ((161,160),(138,137)):
    v=((O[o]-O[c])*g)@W2; s=v*A[y==c].mean(0); order=s.argsort(descending=True)
    print(c,"total",s.sum().item(),"pos",s[s>0].sum().item(),"neg",s[s<0].sum().item(),"top",[(i,round(s[i].item(),3),round(W1[i].norm().item(),2),round(W2[:,i].norm().item(),2),round(b[i].item(),3)) for i in order[:8].tolist()])
    for k in (8,16,32,64,128):
        w=m.enc.layers[1].linear2.weight
        with torch.no_grad():
            old=w.clone();w[:,order[:k]]=0;r=ev(m);w.copy_(old)
        print(" ablate top",k,r)
