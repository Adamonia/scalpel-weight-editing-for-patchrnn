exec(open('a4.py').read().split('for l in range(2)')[0])
sd=m.state_dict();n=lambda v,d=1:F.normalize(v,dim=d)
for l in (0,1):
    a=f'enc.layers.{l}.';W1=sd[a+'linear1.weight'];b=sd[a+'linear1.bias'];W2=sd[a+'linear2.weight'].T
    C=n(W1)@n(W2).T;d=C.diag();o=C[~torch.eye(512,dtype=bool)]
    print(l,"cos diag",d.mean().item(),d.std().item(),"off",o.mean().item(),o.std().item())
    print(" corr bias-|w1|",np.corrcoef(b,W1.norm(dim=1))[0,1],"bias-|w2|",np.corrcoef(b,W2.norm(dim=1))[0,1],"|w1|-|w2|",np.corrcoef(W1.norm(dim=1),W2.norm(dim=1))[0,1])
    for name,M in (('W1row',W1),('W2col',W2),('W1col',W1.T),('W2row',W2.T)):
        S=n(M)@n(M).T;S.fill_diagonal_(0);print(" ",name,"max cos",round(S.abs().max().item(),2),int((S.abs()>.4).sum()))
for k in ['linear1.weight','linear2.weight','linear1.bias','linear2.bias']:
    u,v=sd['enc.layers.0.'+k].flatten(),sd['enc.layers.1.'+k].flatten();print(k,"cos L0-L1",F.cosine_similarity(u,v,dim=0).item())
a='enc.layers.1.'
def sub(dim,idx):
    w=m.enc.layers[1].linear2.weight
    with torch.no_grad():
        old=w.clone()
        if dim==1:w[:,idx]=0
        else:w[idx]=0
        r=ev(m);w.copy_(old)
    return r
for k in range(8): print("units",k*64,sub(1,slice(k*64,k*64+64)),"dims",k*32,sub(0,slice(k*32,k*32+32)))
res=sorted((sub(0,[i])[1],i) for i in range(256));print("dim",res[:8],res[-3:])
