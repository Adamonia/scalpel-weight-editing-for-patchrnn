exec(open('d.py').read().split('print("base"')[0])
L=m.enc.layers[1];c={}
L.linear1.register_forward_pre_hook(lambda mod,i:c.update(h=i[0]))
with torch.no_grad(): m(X)
h=c['h'];mask=(X[2]!=0).float()[...,None];n=mask.sum(1)
W1=L.linear1.weight.detach();b1=L.linear1.bias.detach();W2=L.linear2.weight.detach();b2=L.linear2.bias.detach()
with torch.no_grad():
    A=torch.relu(h@W1.T+b1); F0=A@W2.T+b2
    def ev(f):
        o=m.out((L.norm2(h+f)*mask).sum(1)/n); return (round((o.argmax(1)==y).float().mean().item(),4), round(F.cross_entropy(o,y).item(),4))
    print(ev(F0),ev(F0*0))
    res=[ev(F0-A[...,i:i+1]*W2[:,i])+(i,) for i in range(512)]
    print("by loss",sorted(res,key=lambda r:r[1])[:8]);print("by acc",sorted(res,key=lambda r:-r[0])[:5])
    # FFN output structure
    v=F0[mask[...,0]>0]; hv=h[mask[...,0]>0]
    print("ffn rms",v.pow(2).mean().sqrt().item(),"h rms",hv.pow(2).mean().sqrt().item(),"mean part",v.mean(0).norm().item(),v.norm(dim=1).mean().item())
    print("ev meanonly",ev(v.mean(0).expand_as(F0)),"ev minus mean",ev(F0-v.mean(0)))
for k,v in m.state_dict().items():
    if v.dim()==2 and k!='emb.weight':
        s=torch.linalg.svdvals(v); print(k,[round(a,2) for a in s[:5].tolist()],round(s.median().item(),2))
