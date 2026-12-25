from model import *
m=load()
for k,v in m.state_dict().items():
    if v.dim()==2:
        ws=[(k,v)] if 'in_proj' not in k else [(k+n,v[i*256:(i+1)*256]) for i,n in enumerate("QKV")]
        for k_,w in ws:
            if k_=='emb.weight': w=w[1:]
            s=torch.linalg.svdvals(w.double()); print(k_,[round(a,3) for a in s[:3].tolist()],"med",round(s.median().item(),3),"low",[round(a,4) for a in s[-4:].tolist()])
