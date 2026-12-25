exec(open('a4.py').read().split('def ev')[0])
sd=m.state_dict()
for k in ['self_attn.in_proj_weight','self_attn.out_proj.weight','linear1.weight','linear2.weight']:
    A,B=sd['enc.layers.0.'+k],sd['enc.layers.1.'+k]
    for d in (0,1):
        c=F.cosine_similarity(A,B,dim=1-d)
        print(k,"axis",d,"cos mean %.3f std %.3f min %.3f max %.3f"%(c.mean(),c.std(),c.min(),c.max()),"low",[(i,round(c[i].item(),2)) for i in c.argsort()[:5].tolist()])
    D=B-A;print("  sv diff",[round(a,2) for a in torch.linalg.svdvals(D)[:8].tolist()])
    print("  sv A ",[round(a,2) for a in torch.linalg.svdvals(A)[:8].tolist()]);print("  sv B ",[round(a,2) for a in torch.linalg.svdvals(B)[:8].tolist()])
