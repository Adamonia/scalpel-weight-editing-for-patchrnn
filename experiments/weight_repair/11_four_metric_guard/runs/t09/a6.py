# refinement test: allow rare ReLU6 saturation (pixel fraction eps) at the stem so that dw0 outlier kernels shrink
from bc import *
m=M.load();x,y,_,_=M.diag();x=np.asarray(x);y=np.asarray(y);f0=torch.load('logits0.pt')[1]
A=np.arange(0,300,2);B=np.arange(1,300,2);L=dict(layers(m));names=list(L)
W0=torch.load('weights.pt');W1=torch.load('cle.pt');m.load_state_dict(W0);setfloat(m,set(names));T,_=tmeans(m,x[A])
m.load_state_dict(W1);T1,_=tmeans(m,x[A]);G=[]
h=L['conv_stem'].register_forward_hook(lambda mm,i,o:G.append(o[:,:,::4,::4].transpose(0,1).flatten(1)))
run(m,x[A][:60]);h.remove();G=torch.cat(G,1)
d=W1['blocks.0.0.conv_dw.weight'].abs().flatten(1).max(1).values;s=W1['conv_stem.weight'].abs().flatten(1).max(1).values
print('kernels over 6:',[(i,round(d[i].item(),1),round(s[i].item(),2),'sat frac',round((G[i]>6).float().mean().item(),4),'q99.9',round(G[i].quantile(.999).item(),2)) for i in torch.where(d>6)[0].tolist()])
for eps in (0,1e-3,1e-2):
    a=torch.ones(48)
    if eps:
        q=G.quantile(1-eps,1);a=torch.minimum((6/q.clamp(min=1e-2)).clamp(min=1),(d/2).clamp(min=1)); a=torch.minimum(a,(9.6/s.clamp(min=1e-3)).clamp(min=1))
    Wn={k:v.clone() for k,v in W1.items()}
    Wn['conv_stem.weight']*=a.view(-1,1,1,1);Wn['conv_stem.bias']*=a;Wn['blocks.0.0.conv_dw.weight']/=a.view(-1,1,1,1)
    m.load_state_dict(Wn);setfloat(m,set(names));fo=run(m,x[B]);T2=dict(T1);T2['conv_stem']=T1['conv_stem']*a;setfloat(m,set())
    seqbc(m,x[A],T2);o=run(m,x[B]);print(eps,'dw0 max',round((d/a).max().item(),2),'raw',met(fo,y[B]),'quant',met(o,y[B]),'mse',round(((o-f0[B])**2).mean().item(),4),flush=True)
