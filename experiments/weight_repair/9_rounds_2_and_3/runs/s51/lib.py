import torch,numpy as np,time,json,model as M
torch.set_grad_enabled(False)
orig=M.stored; ident=lambda w,bits=6:w
m=M.load();x,y,names,t=M.diag();y=torch.as_tensor(np.asarray(y)).long()
P=dict(m.named_modules());mods=[(n,k) for n,k in P.items() if isinstance(k,(M.Conv,M.Lin))]
def run(q,n=300,bs=50):
    M.stored=orig if q else ident
    return torch.cat([M.forward(m,x[i:i+bs]) for i in range(0,n,bs)])
def acc(l): return (l.argmax(1)==y[:len(l)]).float().mean().item()
# structure: relu boundaries (conv, next conv) and residual streams
blocks=sorted({n.rsplit('.',1)[0] for n,_ in mods if n.startswith('blocks')})
relu=[('conv_stem','blocks.0.0.conv_dw'),('blocks.0.0.conv_dw','blocks.0.0.conv_pw'),('conv_head','classifier')]
for b in blocks[1:]: relu+=[(b+'.conv_pw',b+'.conv_dw'),(b+'.conv_dw',b+'.conv_pwl')]
prod={'0':['blocks.0.0.conv_pw']};cons={}
for b in blocks[1:]:
    s=b.split('.')[1];prod.setdefault(s,[]).append(b+'.conv_pwl')
    i=int(b.split('.')[2]);cons.setdefault(s if i>0 else str(int(s)-1),[]).append(b+'.conv_pw')
cons['6']=['conv_head']
