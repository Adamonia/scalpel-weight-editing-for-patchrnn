exec(open('e.py').read().split('with torch.no_grad():\n    A=')[0])
for li,l in enumerate(m.enc.layers):
    w1=l.linear1.weight.detach();w2=l.linear2.weight.detach();bb=l.linear1.bias.detach()
    d=(w1*w2.T).sum(1); cs=F.cosine_similarity(w1,w2.T,dim=1)
    n1=w1.norm(dim=1);n2=w2.norm(dim=0)
    print(li,"selfcos",np.round(np.percentile(cs.numpy(),[0,5,50,95,100]),2),"corr n1n2",np.corrcoef(n1,n2)[0,1].round(2),"n1b",np.corrcoef(n1,bb)[0,1].round(2),"n2b",np.corrcoef(n2,bb)[0,1].round(2))
with torch.no_grad():
    A=torch.relu(h@W1.T+b1); F0=A@W2.T+b2
    def ev(f):
        o=m.out((L.norm2(h+f)*mask).sum(1)/n); return (round((o.argmax(1)==y).float().mean().item(),4), round(F.cross_entropy(o,y).item(),4))
    res=[]
    for d in range(256):
        f=F0.clone(); f[...,d]=0; res.append(ev(f)+(d,))
    print("dim by loss",sorted(res,key=lambda r:r[1])[:6])
    fm=F0[mask[...,0]>0]
    s=fm.std(0); print("ffn dim std top",[(i,round(s[i].item(),2)) for i in s.argsort(descending=True)[:6].tolist()],"med",s.median().item())
    hm=h[mask[...,0]>0]; s=hm.std(0); print("h dim std top",[(i,round(s[i].item(),2)) for i in s.argsort(descending=True)[:6].tolist()],"med",s.median().item(),"mean abs top",hm.mean(0).abs().topk(5))
