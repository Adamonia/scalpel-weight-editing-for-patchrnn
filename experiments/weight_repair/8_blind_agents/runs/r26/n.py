exec(open("i.py").read().split("m=M.load()\nfor a,b,T")[0])
import json
def edited():
    m=M.load();d=dict(m.state_dict())
    for e in json.load(open("edit.json")):
        v=torch.tensor(e["values"]);shape=[1]*d[e["name"]].dim();shape[e["axis"]]=-1;d[e["name"]].mul_(v.view(shape))
    return m
L=[n for n,l in M.load().named_modules() if isinstance(l,(M.Conv,M.Lin))]
def correct(names):
    m=edited();d=dict(m.named_modules());delta={}
    for n in names:
        l=d[n];tot=[]
        def h(mod,i,o):
            z=i[0];dw=q(mod.weight)-mod.weight
            tot.append(mod._conv_forward(z,dw,None).mean((0,2,3)))
        hk=l.register_forward_hook(h);fwd(m);hk.remove()   # inputs from the partly corrected quantized model
        c=-torch.stack(tot).mean(0);l.bias+=c;delta[n]=c
    return m,delta
for k in [["conv_stem","blocks.0.0.conv_dw","blocks.1.0.conv_pw"],L[:6],L[:-1]]:
    m,delta=correct(k);print(len(k),"q",stat(m),"float",ev(m,0),flush=True)
    torch.save(delta,"bc%d.pt"%len(k))
