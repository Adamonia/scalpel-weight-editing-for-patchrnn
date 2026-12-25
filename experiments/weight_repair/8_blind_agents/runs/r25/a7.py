from cle import *
import json
ref=model.load(); m=copy.deepcopy(ref); T=cle(m,.5,thr=.03); print('CLE only: float',acc(m,1),'6bit',acc(m))
N={n for n,k in convs(m) if k.weight.numel()<5e5}; gptq(ref,m,T,x[100:220],N)
r=lambda t:json.loads(json.dumps(t.tolist()),parse_float=lambda s:float('%.7g'%float(s)))
E=[]
for n,k in convs(m):
    if n in N: E.append(dict(op='tensor',name=n+'.weight',mode='set',value=r(k.weight.data),index=[None]*k.weight.dim()))
    else: E.append(dict(op='vector',name=n+'.weight',axis=1,mode='scale',values=r(1/T['conv_head'])))
    E.append(dict(op='vector',name=n+'.bias',axis=0,mode='set',values=r(k.bias.data)))
json.dump(E,open('edit.json','w')); 
d=dict(convs(m))
for e in E:
    if e['op']=='tensor': d[e['name'][:-7]].weight.data=torch.tensor(e['value'])
print('final 6bit',acc(m),'on 180 images not used for statistics',(torch.cat([fwd(m,x[:100]),fwd(m,x[220:])]).argmax(1).numpy()==np.r_[y[:100],y[220:]]).mean())
