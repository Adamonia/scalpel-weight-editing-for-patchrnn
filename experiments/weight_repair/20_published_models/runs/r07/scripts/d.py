import torch,model
s=torch.load('weights.pt',weights_only=True,mmap=True)
for l in range(12):
    p=f'layers.{l}.'
    for n in 'qkvo':
        w=s[p+n+'.weight'];h=w.T if n=='o' else w
        a=h.reshape(12,-1).std(1)
        print(l,n,' '.join('%.0f'%(x*1000) for x in a.tolist()))
    for n in ['norm1.weight','norm2.weight']:
        x=s[p+n];print(n,'neg',int((x<0).sum()),'min %.3f med %.3f'%(x.min(),x.median()))
r=s['word.weight'].norm(dim=1)
print(torch.histc(r,20,0,2).int().tolist())
