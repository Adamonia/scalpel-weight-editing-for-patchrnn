from model import *
sd={k:v.float() for k,v in torch.load(HERE+"weights.pt",weights_only=True,mmap=True).items()}
# outlier rows/cols/entries per tensor (robust z on log norms)
for k,v in sd.items():
    if k.startswith(("word","pos")): continue
    for ax in range(v.dim()):
        n=v.norm(dim=1-ax) if v.dim()==2 else v.abs()
        l=(n+1e-9).log();med=l.median();mad=(l-med).abs().median()*1.48+1e-6
        z=(l-med)/mad
        i=z.abs().argmax().item()
        if z.abs()[i]>7 and v.dim()==2: print(k,"ax",ax,"n>7:",(z.abs()>7).sum().item(),"worst",i,round(z[i].item(),1),round(n[i].item(),3),"med",round(med.exp().item(),3))
        if v.dim()==1:
            z2=(v-v.median())/((v-v.median()).abs().median()*1.48+1e-9)
            if z2.abs().max()>12 and 'k.bias' not in k: print(k,"vec",z2.abs().argmax().item(),v[z2.abs().argmax()].item(),round(v.median().item(),3),(z2.abs()>12).sum().item())
    if v.dim()==2:
        s=torch.linalg.svdvals(v); print(k,"sv top",[round(x,2) for x in s[:3].tolist()],"med",round(s.median().item(),3),"min",round(s[-1].item(),4))
