from lib import *
import json
sd,ch=torch.load('ar.pt',weights_only=False); _,_,S,nodes=torch.load('cle.pt',weights_only=False)
o=M.load().state_dict(); col={}
for p,c,k in nodes:
    for n in c: col[n]=1/S[p[0]]
r=lambda t:json.loads(json.dumps(t.tolist()),parse_float=lambda s:float('%.8g'%float(s)))
E=[]
for n in [k[:-7] for k in o if k.endswith('.weight')]:
    w=n+'.weight'
    if n in ch: E.append(dict(op='tensor',name=w,mode='set',value=r(sd[w]),index=[None]*o[w].dim()))
    else:
        E.append(dict(op='vector',name=w,axis=0,mode='scale',values=r(S[n])))
        if not n.endswith('dw'): E.append(dict(op='vector',name=w,axis=1,mode='scale',values=r(col[n])))
        t=o[w]*S[n].view(-1,*[1]*(o[w].dim()-1))*col[n].view(1,-1,*[1]*(o[w].dim()-2)); print(n,((t-sd[w]).abs().max()/sd[w].abs().max()).item())
    E.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=r(sd[n+'.bias'])))
json.dump(E,open('edit.json','w'))
