"""Study 18: outputs of the photograph models for each option of the toolbox that scales a layer or a group of layers (600 photographs, no labels). The choice is made later on another computer."""
import os,sys,re,time,importlib.util;H=os.path.dirname(os.path.abspath(__file__))+os.sep;import numpy as np,torch;os.makedirs(H+'tb',exist_ok=True);DEV='cuda' if torch.cuda.is_available() else 'cpu'
for c in ['p5','p1','p2','p6','p3','p4']:
    d=H+'models/'+c+'/';s=importlib.util.spec_from_file_location('m'+c,d+'model.py');M=importlib.util.module_from_spec(s);s.loader.exec_module(M);X=np.concatenate([M.diag()[0],np.load(d+'guard_x.npy')]);t=time.time();m=M.load().to(DEV).requires_grad_(False);G={}
    mu=torch.tensor([.485,.456,.406]).view(1,3,1,1);sd=torch.tensor([.229,.224,.225]).view(1,3,1,1);B=[((torch.from_numpy(X[i:i+100]).permute(0,3,1,2).float()/255-mu)/sd).to(DEV) for i in range(0,600,100)]
    @torch.no_grad()
    def f(): return torch.cat([m(b) for b in B]).float().cpu().numpy()
    for n,p in m.named_parameters():
        if p.dim()>=2: G.setdefault(n,[n]);G.setdefault(re.sub(r'\d+','*',n)+' (group)',[]).append(n)
    P=dict(m.named_parameters());O={'nothing':f()}
    for g,l in G.items():
        if g.endswith('(group)') and len(l)<2: continue
        for q in(.25,.5,2.):
            old=[P[n].clone() for n in l];[P[n].mul_(q) for n in l];O[f'{g} x{q}']=f();[P[n].copy_(o) for n,o in zip(l,old)]
    np.savez_compressed(H+f'tb/{c}.npz',**O);print(c,len(O),'options','%.0f s'%(time.time()-t),flush=True)
print('END')
