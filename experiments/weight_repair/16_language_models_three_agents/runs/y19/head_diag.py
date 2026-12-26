import sys,torch,numpy as np
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag()
y=np.array(y)
feats=[];feats_nf=[];lens=[]
with torch.no_grad():
  for a in range(0,300,50):
    X=x[a:a+50]
    L=max(len(t) for t in X)
    ids=torch.tensor([list(t)+[0]*(L-len(t)) for t in X])
    att=torch.tensor([[1]*len(t)+[0]*(L-len(t)) for t in X]).long()
    h=m.lm(input_ids=ids,attention_mask=att,use_cache=False).last_hidden_state.float()
    w=att[...,None].float()
    feats.append(((h*w).sum(1)/w.sum(1)))
    w2=w.clone(); w2[:,0]=0
    feats_nf.append(((h*w2).sum(1)/w2.sum(1)))
    lens+= [len(t) for t in X]
F1=torch.cat(feats);F2=torch.cat(feats_nf)
W=m.out.weight.detach();b=m.out.bias.detach()
def acc(Fx,bias=True):
    lg=Fx@W.T+(b if bias else 0)
    p=lg.argmax(1).numpy()
    return (p==y).mean(), len(set(p.tolist()))
print("full pool, with bias:",acc(F1))
print("full pool, no bias:",acc(F1,False))
print("no-first-token pool, with bias:",acc(F2))
print("no-first-token pool, no bias:",acc(F2,False))
print("feature norm full",float(F1.norm(dim=1).mean()),"nf",float(F2.norm(dim=1).mean()))
print("across-sample std per dim full: mean",float(F1.std(0).mean()),"nf",float(F2.std(0).mean()))
top=F1.std(0).topk(5)
print("most variable dims full",[(int(i),round(float(F1.std(0)[i]),3)) for i in top.indices])
dimmean=F1.mean(0).abs().topk(5)
print("largest mean dims full",[(int(i),round(float(F1.mean(0)[i]),2)) for i in dimmean.indices])
print("corr length vs feature norm", np.corrcoef(lens, F1.norm(dim=1).numpy())[0,1])
torch.save({"F1":F1,"F2":F2,"y":y},"/home/claude/runs14/y19/feats.pt")
