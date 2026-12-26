import torch,numpy as np,model as M
x,y,c,t=M.diag();y=torch.as_tensor(np.asarray(y))
def go(tag,sd,quant=True):
    m=M.load()
    if sd: s=torch.load(sd);m.load_state_dict(s.get('q',s))
    S=M.stored
    if not quant: M.stored=lambda w,bits=6:w
    sat={}
    m.conv_head.register_forward_hook(lambda a,i,o:sat.setdefault('h',[]).append((o>0).float().mean().item()))
    with torch.no_grad(): l=torch.cat([M.forward(m,x[i:i+10]) for i in range(0,300,10)])
    M.stored=S;L=torch.nn.functional.cross_entropy(l,y,reduction='none')
    print(tag,'acc',(l.argmax(1)==y).float().mean().item(),'loss med',L.median().item(),'mean',L.mean().item(),'max',L.max().item(),'logit std',l.std().item(),'top-mean',(l.amax(1)-l.mean(1)).mean().item(),'head active',np.mean(sat['h']))
go('float',None,False);go('cle+bc','fixed.pt');go('cle+sum+bc','fixed2.pt');go('cle+sum, float weights','fixed2.pt',False)
