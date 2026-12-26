"""Fixed fine-tuning recipe for the rounded photograph models. The rounding stays in the loop (straight-through gradient). 12 settings, the best one on guard accuracy is kept."""
import copy,time,numpy as np,torch,torch.nn as nn
def ste(m):          # forward pass with rounded weights, gradient passes to the stored weights
    for x in m.modules():
        if type(x).__name__=='Conv': x.forward=lambda z,s=x:s._conv_forward(z,s.weight+(ROUND(s.weight)-s.weight).detach(),None)
        if type(x).__name__=='Lin': x.forward=lambda z,s=x:nn.functional.linear(z,s.weight+(ROUND(s.weight)-s.weight).detach(),s.bias)
    return m
def grid(m0,forward,stored,X,y,Xg,yg,seed=0,log=print):
    global ROUND;ROUND=stored;dev='cuda' if torch.cuda.is_available() else 'cpu';best=(-1,None,None);R=[];T0=time.time();base=copy.deepcopy(m0).to(dev);yy=torch.as_tensor(np.asarray(y)).long().to(dev)
    for upd in(False,True):
        for lr in(1e-5,1e-4,1e-3):
            for ep in(4,12):
                torch.manual_seed(seed);g=np.random.default_rng(seed);m=ste(copy.deepcopy(base));P=list(m.parameters());[p.requires_grad_(True) for p in P];n=-(-len(y)//20);o=torch.optim.AdamW(P,lr,weight_decay=0.);sc=torch.optim.lr_scheduler.LambdaLR(o,lambda k:max(.02,1-k/(ep*n)));m.train(upd)
                with torch.enable_grad():
                    for e in range(ep):
                        p=g.permutation(len(y))
                        for i in range(0,len(p),20): j=p[i:i+20];l=nn.functional.cross_entropy(forward(m,X[j]),yy[j]);o.zero_grad();l.backward();o.step();sc.step()
                m.eval()
                with torch.no_grad(): a=100*float(np.mean(np.concatenate([forward(m,Xg[i:i+50]).argmax(1).cpu().numpy() for i in range(0,len(Xg),50)])==yg))
                rec=dict(batch_norm='statistics updated' if upd else 'statistics kept',lr=lr,epochs=ep);R.append({**rec,'guard':round(a,2)});log(R[-1])
                if a>best[0]: best=(a,rec,{k:v.detach().cpu().clone() for k,v in m.state_dict().items()})
                del m
    return best[0],best[1],best[2],dict(settings=R,seconds=round(time.time()-T0,1),device=dev)
