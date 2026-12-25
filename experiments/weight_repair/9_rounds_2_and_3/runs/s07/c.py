from model import *
m=load();x,y,c,t=diag();y=np.array(y)
for n,v in m.named_parameters():
    if v.dim()>=2:
        M=v.detach().reshape(v.shape[0],-1);s=torch.linalg.svdvals(M)
        k=v.dim()==4 and v.shape[2]==3
        print(n,'sv',s[:5].numpy().round(2),'min',round(s[-1].item(),3),'kurt',round(((M-M.mean())**4).mean().item()/M.var().item()**2,2))
# stats of channel means per class at last features
with torch.no_grad():
    z=(torch.from_numpy(x).float().unsqueeze(1)/255-.3)
    for i,bl in enumerate(m.body):
        a=F.relu(bl.b1(bl.c1(z)));mn=bl.b2(bl.c2(a));sh=bl.sh(z);z=F.relu(mn+sh)
        print(i,'main std %.3f sh std %.3f'%(mn.std(),sh.std()),'dead',(z.amax((0,2,3))<1e-6).sum().item(),'ch mean',z.mean((0,2,3)).numpy().round(2))
    f=z.mean((2,3))
    print('fc row mean',m.fc.weight.mean(1).numpy().round(3),'norm',m.fc.weight.norm(dim=1).numpy().round(2),'bias',m.fc.bias.numpy().round(3))
    mu=torch.stack([f[y==k].mean(0) for k in range(10)]);mu-=mu.mean(0)
    W=m.fc.weight-m.fc.weight.mean(0)
    print('cos fc/classmean matrix diag',F.cosine_similarity(W,mu).numpy().round(2))
