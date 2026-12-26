import sys,torch,numpy as np
sys.path.insert(0,"/home/claude/runs14/y19")
import model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag(); y=np.array(y)
W=m.out.weight.detach(); b=m.out.bias.detach()
def run_feats(model):
    out=[]
    with torch.no_grad():
        for a in range(0,300,50):
            X=x[a:a+50]; L=max(len(t) for t in X)
            ids=torch.tensor([list(t)+[0]*(L-len(t)) for t in X])
            att=torch.tensor([[1]*len(t)+[0]*(L-len(t)) for t in X]).long()
            h=model.lm(input_ids=ids,attention_mask=att,use_cache=False).last_hidden_state.float()
            w=att[...,None].float(); out.append((h*w).sum(1)/w.sum(1))
    return torch.cat(out)
def metrics(F):
    lg=F@W.T+b; p=lg.argmax(1).numpy()
    Fn=torch.nn.functional.normalize(F-F.mean(0),dim=1); S=Fn@Fn.T; S.fill_diagonal_(-9)
    nn=S.argmax(1).numpy()
    return dict(acc=round(float((p==y).mean()),4),nn1=round(float((y[nn]==y).mean()),4),cent_acc=round(float(((lg-lg.mean(0)).argmax(1).numpy()==y).mean()),4))
print("baseline",metrics(run_feats(m)))
m.lm.layers[3].mlp.down_proj.weight.data[:,962]=0
print("ablate down col 962 layer3",metrics(run_feats(m)))
