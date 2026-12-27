import torch,model
m=model.load()
X,y,cn,t=model.diag();voc=open('vocab.txt').read().split('\n')
o=model.forward(m,X)[:,1]
torch.save(o,'base.pt')
E=[i for i in range(300) if (o[i]>0)!=y[i]]
for i in E[::3]:
    print(y[i],round(o[i].item(),1),len(X[i]),(t[i] if t else ' '.join(voc[j] for j in X[i]))[:220].replace('\n',' '))
