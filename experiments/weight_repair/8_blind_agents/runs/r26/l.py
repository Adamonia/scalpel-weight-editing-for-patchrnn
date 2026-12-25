import model as M, torch, json
torch.set_grad_enabled(False)
log=[("conv_stem","blocks.0.0.conv_dw",2.794),("blocks.1.0.conv_pw","blocks.1.0.conv_dw",1.405),("conv_stem","blocks.0.0.conv_dw",2.095),("blocks.1.0.conv_dw","blocks.1.0.conv_pwl",1.172)];m=M.load();d=dict(m.named_modules());F={}
def mul(k,axis,s): F[(k,axis)]=F.get((k,axis),1)*s
for a,b,T in log:
    A,B=d[a],d[b];s=torch.clamp(T/A.weight.abs().flatten(1).amax(1).clamp(min=1e-12),max=1)
    A.weight*=s.view(-1,1,1,1);A.bias*=s;ax=0 if B.groups>1 else 1
    B.weight/=s.view(-1,1,1,1) if ax==0 else s.view(1,-1,1,1)
    mul(a+".weight",0,s);mul(a+".bias",0,s);mul(b+".weight",ax,1/s)
json.dump([{"op":"vector","name":k,"axis":ax,"mode":"scale","values":v.tolist()} for (k,ax),v in F.items()],open("edit.json","w"))
print(log)
