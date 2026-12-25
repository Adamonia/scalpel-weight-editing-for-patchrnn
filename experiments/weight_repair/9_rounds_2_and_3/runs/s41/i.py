from model import *
m=load()
for k,v in m.state_dict().items():
    if v.dim()<2: continue
    M=v.flatten(1);s=torch.linalg.svdvals(M);C=F.normalize(M,dim=1)@F.normalize(M,dim=1).T;C.fill_diagonal_(0)
    z=(v-v.mean())/v.std()
    print(k,"unique",len(torch.unique(v)),v.numel(),"kurt",round((z**4).mean().item(),2),"sv",np.round((s/s[0]).numpy()[::max(1,len(s)//12)],2),"maxcos",round(C.abs().max().item(),2))
    if v.dim()==3:
        print("  tap norms",np.round(v.norm(dim=(0,1)).numpy(),2)[:40]); print("  inch norm q",np.round(np.quantile(v.norm(dim=(0,2)).numpy(),[0,.1,.5,.9,1]),3))
