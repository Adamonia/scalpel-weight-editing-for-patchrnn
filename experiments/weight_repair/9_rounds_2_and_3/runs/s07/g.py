from model import *
m=load();x,y,c,t=diag();Y=torch.tensor(np.array(y))
def ev():
    with torch.no_grad(): o=forward(m,x)
    return round(F.cross_entropy(o,Y).item(),3),int((o.argmax(1)==Y).sum())
p=m.body[2].sh.weight;W=p.data.clone()
print('median',W.median().item(),'mean',W.mean().item(),'frac>0',(W>0).float().mean().item())
print(np.histogram(W.numpy(),bins=16)[0],np.histogram(W.numpy(),bins=16)[1].round(2))
for a in (.02,.035,.054,.07,.09,.11):
    p.data=W-a;print('const',a,ev())
p.data=W-W.mean((0,),keepdim=True);print('colmean',ev())
p.data=W-W.mean((1,),keepdim=True);print('rowmean',ev())
p.data=W
