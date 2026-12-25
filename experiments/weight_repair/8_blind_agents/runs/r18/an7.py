import sys; sys.path.insert(0,'/home/claude/runs7/r18')
import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load(); x,y,cn,t=M.diag(); x=np.asarray(x,dtype=np.float32); y=np.asarray(y)
W8=m.l[8].weight.detach().numpy().astype(np.float64)
with torch.no_grad():
    h=torch.from_numpy(x).flatten(1)
    for l in m.l[:-1]: h=torch.relu(l(h))
    H=h.numpy().astype(np.float64)
mu=H.mean(0)
C=np.array([H[y==c].mean(0)-mu for c in range(10)])
for c in [4,7,8,5]:
    contrib=W8[c]*C[c]
    o=np.argsort(contrib)
    print('class',c,'worst units',o[:6].tolist(),'contrib',np.round(contrib[o[:6]],3),'W8',np.round(W8[c,o[:6]],3),'dmean',np.round(C[c,o[:6]],2))
    print('   best units',o[-4:].tolist(),np.round(contrib[o[-4:]],3))
# units where W8 column sign disagrees with the majority of classes
S=np.sign(W8); dsign=np.sign(C)
agree=(S*dsign)
print('agreement per unit: min',np.round(agree.sum(0).min(),1),'units with sum<0:',np.where(agree.sum(0)<0)[0].tolist())
print('unit 240 W8 col',np.round(W8[:,240],3),'C',np.round(C[:,240],2))
print('unit 241 W8 col',np.round(W8[:,241],3),'C',np.round(C[:,241],2))
