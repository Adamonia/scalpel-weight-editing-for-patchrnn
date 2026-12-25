import sys; sys.path.insert(0,'/home/claude/runs8/s54')
import torch, numpy as np
from model import load, forward, diag
m=load(); x,y,cn,t=diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
sd={k:v.numpy().astype(np.float64) for k,v in m.state_dict().items()}
U={};S={};V={}
for k in ['l1.weight','l2.weight','l3.weight']:
    u,s,vt=np.linalg.svd(sd[k],full_matrices=False); U[k]=u;S[k]=s;V[k]=vt
    print(k,"s1 %.3f s2 %.3f s3 %.3f"%(s[0],s[1],s[2]),"v1 mean %.3f  v1 cos-with-ones %.3f"%(vt[0].mean(), vt[0].sum()/np.sqrt(len(vt[0]))), "u1 mean %.3f"%u[:,0].mean(), "u1 norm-entries min %.3f max %.3f"%(u[:,0].min(),u[:,0].max()))
print("cos u1(l2) vs u1(l3)", abs(U['l2.weight'][:,0]@U['l3.weight'][:,0]).round(3), "cos v1(l2) vs v1(l3)", abs(V['l2.weight'][0]@V['l3.weight'][0]).round(3))
print("cos v1(l3) with l2 output u1", abs(V['l3.weight'][0]@U['l2.weight'][:,0]).round(3))
# Activation projection on the rank-1 input direction
acts={}
def hk(n):
    def f(mod,i,o): acts[n]=o.detach()
    return f
m.l1.register_forward_hook(hk('l1')); m.l2.register_forward_hook(hk('l2')); m.l3.register_forward_hook(hk('l3'))
with torch.no_grad(): forward(m,x)
for k,n in [('l2','l2'),('l3','l3')]:
    pass
h1=acts['l1'].numpy(); h2=acts['l2'].numpy()
p2=h1@V['l2.weight'][0]; p3=h2@V['l3.weight'][0]
print("l2 input-proj on v1: mean %.3f std %.3f"%(p2.mean(),p2.std()), " l3 input-proj on v1: mean %.3f std %.3f"%(p3.mean(),p3.std()))
print("corr of proj with label l2: %.3f l3: %.3f"%(np.corrcoef(p2,y)[0,1],np.corrcoef(p3,y)[0,1]))
print("v1 of l2 vs v1 of l3 sign-aligned cos", (V['l2.weight'][0]@V['l3.weight'][0]).round(3))
# do the rank-1 pieces only drive mean?
print("sorted abs entries of u1 l3",np.sort(np.abs(U['l3.weight'][:,0]))[::-1][:10].round(3))
print("u1 l3 entries sign count pos",(U['l3.weight'][:,0]>0).sum(),"neg",(U['l3.weight'][:,0]<0).sum())
print("u1 l2 entries sign count pos",(U['l2.weight'][:,0]>0).sum(),"neg",(U['l2.weight'][:,0]<0).sum())
