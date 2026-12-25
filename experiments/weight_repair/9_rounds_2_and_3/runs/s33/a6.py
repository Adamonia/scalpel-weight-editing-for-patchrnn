import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
m=M.load(); x,y,names,texts=M.diag(); y=np.array(y)
store={}
def mk(n):
    def hk(mod,inp,out): store[n]=out.detach().numpy() if torch.is_tensor(out) else out
    return hk
m.out.register_forward_hook(lambda mod,i,o: store.__setitem__('pool',i[0].detach().numpy()))
m.enc.layers[0].register_forward_hook(mk('L0'));m.enc.layers[1].register_forward_hook(mk('L1'))
m.word_vecs if False else None
with torch.no_grad(): M.forward(m,x)
P=store['pool']; mu=P.mean(0); sd=P.std(0)
print("pool mean norm",np.linalg.norm(mu),"per-sample norm",np.linalg.norm(P,axis=1).mean())
o=np.argsort(-np.abs(mu))[:8]; print("top mean dims",[(int(i),round(float(mu[i]),2),round(float(sd[i]),2)) for i in o])
print("std ratio dims",np.argsort(-np.abs(mu)/(sd+1e-6))[:5])
L1=store['L1'] ; print("L1 out shape",L1.shape)
Lm=L1.reshape(-1,256); print("L1 token per-dim absmax top",np.argsort(-np.abs(Lm).max(0))[:6], np.sort(np.abs(Lm).max(0))[-6:].round(1))
