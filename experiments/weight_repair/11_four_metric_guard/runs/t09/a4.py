from bc import *
m=M.load();x,y,_,_=M.diag();x=np.asarray(x);y=np.asarray(y);f0=torch.load('logits0.pt')[1]
A=np.arange(0,300,2);B=np.arange(1,300,2);L=dict(layers(m));names=list(L)
ag=lambda o,i:round((o.argmax(1)==f0[i].argmax(1)).float().mean().item(),4)
for tag in ('weights.pt','cle.pt'):
    m.load_state_dict(torch.load(tag));setfloat(m,set(names));T,_=tmeans(m,x[A]);setfloat(m,set())
    seqbc(m,x[A],T);o=run(m,x[B]);print(tag,'+BC, unseen half',met(o,y[B]),'agree',ag(o,B),'mse',((o-f0[B])**2).mean().item(),flush=True)
    torch.save(m.state_dict(),'bc_'+tag)
# which layers carry the remaining error: switch one layer to raw weights
C=B[:60]
for n in names[:12]+[k for k in names[12:] if 'dw' in k or 'pwl' in k]:
    setfloat(m,{n});o=run(m,x[C]);print(n,round(((o-f0[C])**2).mean().item(),4),end='; ',flush=True)
setfloat(m,set());o=run(m,x[C]);print('\nnone',((o-f0[C])**2).mean().item())
