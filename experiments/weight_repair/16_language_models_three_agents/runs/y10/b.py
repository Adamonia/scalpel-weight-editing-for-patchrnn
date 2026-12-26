from model import *
sd={k:v.float() for k,v in torch.load('weights.pt',weights_only=True,mmap=True).items()}
def rz(x):
    med=x.median();mad=(x-med).abs().median()*1.4826+1e-9;return (x-med)/mad
out=[]
for k,v in sd.items():
    if v.dim()==2 and k!='word.weight':
        for dim,lab in((1,'row'),(0,'col')):
            n=v.norm(dim=dim);z=rz(n.log()) 
            i=z.abs().argmax().item()
            out.append((abs(z[i].item()),k,lab,i,n[i].item(),n.median().item(),int((z.abs()>6).sum())))
    if v.dim()==1:
        z=rz(v);i=z.abs().argmax().item();out.append((abs(z[i].item()),k,'el',i,v[i].item(),v.median().item(),int((z.abs()>8).sum())))
for o in sorted(out,reverse=True)[:30]: print(o)
print('heads')
for i in range(12):
    for n in ['q','k','v','o']:
        w=sd[f'layers.{i}.{n}.weight'];h=w.reshape(12,64,768).norm(dim=(1,2)) if n!='o' else w.reshape(768,12,64).norm(dim=(0,2))
        print(i,n,' '.join(f'{a:.2f}' for a in h.tolist()))
for i in range(12):
    for n in ['norm1','norm2']:
        w=sd[f'layers.{i}.{n}.weight'];print(i,n,'neg',(w<0).sum().item(),'mean %.3f min %.3f'%(w.mean(),w.min()), 'bias mean %.3f'%sd[f'layers.{i}.{n}.bias'].mean())
