import model,torch,numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
m=model.load();x,y,c,_=model.diag();y=np.asarray(y)
with torch.no_grad(): z=model.forward(m,x).numpy()
p=z.argmax(1);C=np.zeros((10,10),int);np.add.at(C,(y,p),1);print((p==y).mean());print(C);print('mean logit',z.mean(0),'std',z.std(0))
print('fc bias',m.fc.bias.data.numpy(),'\nrownorm',m.fc.weight.data.norm(dim=1).numpy(),'\nrowmean',m.fc.weight.data.mean(1).numpy())
acts={}
for i,l in enumerate(m.f): l.register_forward_hook(lambda s,a,o,i=i:acts.__setitem__(i,(a[0],o)))
with torch.no_grad(): model.forward(m,x)
sd=m.state_dict()
for k,v in sd.items(): print(k,tuple(v.shape),'mean %.4f std %.4f min %.3f max %.3f'%(v.float().mean(),v.float().std() if v.numel()>1 else 0,v.min(),v.max()))
for i in(0,3,6,9):
    w=sd[f'f.{i}.weight'];b=m.f[i+1];a=acts[i+1][0]
    mu=a.mean((0,2));va=a.var((0,2))
    print('--- layer',i);print('wnorm',w.flatten(1).norm(dim=1).numpy());print('in-chan norm',w.norm(dim=(0,2)).numpy())
    print('gamma',b.weight.data.numpy());print('beta',b.bias.data.numpy());print('conv bias',sd[f'f.{i}.bias'].numpy())
    print('shift (mu-rm)/rs',((mu-b.running_mean)/b.running_var.sqrt()).numpy());print('var ratio',(va/b.running_var).numpy())
    print('active frac',(acts[i+2][1]>0).float().mean((0,2)).numpy())
