import torch, numpy as np
sd=torch.load('/home/claude/runs11/t16/weights.pt',weights_only=True)
for name in ['blocks.3.2.conv_dw','blocks.4.2.conv_dw','blocks.0.0.conv_dw','blocks.5.2.conv_dw','blocks.3.2.conv_pwl']:
    w=sd[name+'.weight'].float() if not name.endswith('pwl') else sd[name+'.weight'].float()
    rn=w.flatten(1).abs().max(1).values
    top=torch.argsort(rn,descending=True)[:4]
    med=rn.median()
    print(name,'absmax median',round(med.item(),3),'top',[(int(i),round(rn[i].item(),2)) for i in top])
    print('  bias top', [round(sd[name.replace('weight','')+'bias'][i].item() if False else 0,2) for i in top])
w=sd['blocks.3.2.conv_dw.weight'].float().flatten(1); bb=sd['blocks.3.2.conv_dw.bias'].float()
top=torch.argsort(w.abs().max(1).values,descending=True)[:3]
for i in top: print('ch',int(i),'weights',w[i].numpy().round(2),'bias',round(bb[i].item(),3))
