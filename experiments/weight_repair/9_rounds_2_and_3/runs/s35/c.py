exec(open('b.py').read().split('P=m.pos')[0].split('import collections')[0])
def acc():
    with torch.no_grad(): o=forward(m,x); return (o.argmax(1)==y).float().mean().item(), round(F.cross_entropy(o,y).item(),4)
L=m.enc.layers[1]
acts=[]
h=L.linear1.register_forward_hook(lambda mod,i,o:acts.append((torch.relu(o),)))
X=pack(list(x)); 
with torch.no_grad(): m(X)
h.remove()
a=acts[0][0]; mask=X[2]!=0; a=a[mask]
contrib=a.mean(0)*L.linear2.weight.detach().norm(dim=0)
print("contrib top",[(i,round(contrib[i].item(),3),round((a[:,i]>0).float().mean().item(),2)) for i in contrib.argsort(descending=True)[:8].tolist()])
res=[]
for i in range(512):
    o=L.linear2.weight.data[:,i].clone(); L.linear2.weight.data[:,i]=0; res.append(acc()+(i,)); L.linear2.weight.data[:,i]=o
print(sorted(res,key=lambda r:r[1])[:8]); print(sorted(res,key=lambda r:-r[0])[:5])
W1=L.linear1.weight.detach();W2=L.linear2.weight.detach()
for i in [r[2] for r in sorted(res,key=lambda r:r[1])[:4]]+[456]:
    print(i,W1[i].norm().item(),L.linear1.bias[i].item(),W2[:,i].norm().item())
