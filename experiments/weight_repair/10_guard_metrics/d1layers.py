import copy,json,torch,numpy as np;from study7 import *;import blind8,quant as Q
torch.set_num_threads(2);m,fw,X,y,sp,_=blind8.blind('2d1');X=X[:60];e=copy.deepcopy(m);e.load_state_dict(torch.load('blind8runs/s27/edited_model.pt',weights_only=False))
L=[n for n,z in m.named_modules() if isinstance(z,Q.QConv)] or [n for n,z in m.named_modules() if isinstance(z,torch.nn.Conv2d)];print(len(L),Q.QConv.mode)
def outs(q,mode):
    Q.QConv.mode=mode;o={};hs=[dict(q.named_modules())[n].register_forward_hook(lambda a,i,u,n=n:o.__setitem__(n,torch.relu(u).transpose(0,1).flatten(1)[:, ::7].double())) for n in L]
    with torch.no_grad(): fw(q,X)
    [h.remove() for h in hs];Q.QConv.mode='tensor';return o
def co(a,b): a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True);d=(a.norm(dim=1)*b.norm(dim=1));k=(a.norm(dim=1)>1e-6);c=torch.where(d>1e-9,(a*b).sum(1)/d.clamp(min=1e-12),torch.zeros_like(d));return c[k].mean().item()
f=outs(m,'float');a=outs(m,'tensor');b=outs(e,'tensor');O=json.load(open('anatomy10.json'));O['d1']={'before':[co(f[n],a[n]) for n in L],'after':[co(f[n],b[n]) for n in L]};json.dump(O,open('anatomy10.json','w'));print(np.round(O['d1']['before'],2).tolist());print(np.round(O['d1']['after'],2).tolist())
