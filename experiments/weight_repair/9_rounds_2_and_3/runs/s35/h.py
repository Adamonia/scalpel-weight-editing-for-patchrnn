exec(open('e.py').read().split('with torch.no_grad():\n    A=')[0])
W=m.out.weight.detach();b=m.out.bias.detach()
c2={}
m.out.register_forward_pre_hook(lambda mod,i:c2.update(z=i[0]))
with torch.no_grad(): o=m(X)
z=c2['z'];p=o.argmax(1)
for c_,a in ((138,137),(161,160),(116,None),(166,None)):
    s=y==c_; rank=(o[s]>o[s,c_:c_+1]).sum(1)
    print(c_,cn[c_],"median rank",rank.float().median().item(),"top mean logits",[(j,round(o[s].mean(0)[j].item(),2)) for j in o[s].mean(0).argsort(descending=True)[:6].tolist()],"own",round(o[s,c_].mean().item(),2))
    if a is not None:
        d=z[y==c_].mean(0)-z[y==a].mean(0)
        sc=F.cosine_similarity(W,d[None]); print(" diffnorm",d.norm().item(),"zn",z[s].norm(dim=1).mean().item(),"rows aligned",[(j,round(sc[j].item(),2)) for j in sc.argsort(descending=True)[:5].tolist()],"own",round(sc[c_].item(),2),"a",round(sc[a].item(),2))
seen=sorted(set(y.tolist()));bad=[(c_,int((y==c_).sum())) for c_ in seen if int(((p==y)&(y==c_)).sum())==0]
print("never right",bad,len(seen))
for k in (137,138,160,161,140): print(k,cn[k],W[k].norm().item(),b[k].item(),np.percentile(W[k].numpy(),[0,50,100]))
print([cn[i] for i in (139,140,141,162)])
