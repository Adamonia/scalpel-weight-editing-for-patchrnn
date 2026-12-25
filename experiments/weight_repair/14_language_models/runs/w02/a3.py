import torch,numpy as np,model as M,collections
m=M.load();X,y,c,t=M.diag();y=np.array(y);sd=m.state_dict();Y=torch.tensor(y)
F=[];cap={}
m.out.register_forward_hook(lambda mod,i,o:F.append(i[0]))
big={7:[2159,111],8:[2341,589,881],9:[885,413],10:[2313,1062],6:[2729,3041]}
A={l:[] for l in big};DM={}
for l in big: m.layers[l].up.register_forward_hook(lambda mod,i,o,l=l:A[l].append((o[...,big[l]],)))
for l in range(12): m.layers[l].norm2.register_forward_hook(lambda mod,i,o,l=l:DM.setdefault(l,[]).append(i[0].abs().amax((0,1))))
q=sorted(range(300),key=lambda i:len(X[i]));bt=[q[a:a+50] for a in range(0,300,50)]
for j in bt: M.run(m,[X[i] for i in j])
f=torch.zeros(300,768)
for j,a in zip(bt,F): f[j]=a
np.save('feat.npy',f.numpy())
for l in big:
    print('layer',l)
    for k,n in enumerate(big[l]):
        r=[]
        for j,a in zip(bt,A[l]):
            for bi,i in enumerate(j):
                for pos,tok in enumerate(X[i]): r.append((a[0][bi,pos,k].item(),tok,pos))
        r.sort(reverse=True);cc=collections.Counter(z[1] for z in r[:600]);print(n,'top',[(round(z[0],1),z[1],z[2]) for z in r[:5]],'n>5',sum(z[0]>5 for z in r),'of',len(r),cc.most_common(4),'med',round(r[len(r)//2][0],2),'min',round(r[-1][0],2), 'bias',sd[f'layers.{l}.up.bias'][n].item(),'top dims',sd[f'layers.{l}.down.weight'][:,n].abs().topk(3).indices.tolist(),sd[f'layers.{l}.down.weight'][:,n].abs().topk(3).values.tolist(),'in dims',sd[f'layers.{l}.up.weight'][n].abs().topk(3))
for l in DM: v=torch.stack(DM[l]).amax(0).topk(3);print(l,'max pre-norm2',v.indices.tolist(),[round(a,1) for a in v.values.tolist()])
W=sd['out.weight'];b=sd['out.bias']
Wc=W-W.mean(0);fc=f-f.mean(0)
print('feat norm',f.norm(dim=1).mean().item(),'mean feat norm',f.mean(0).norm().item(),'mean feat top',f.mean(0).abs().topk(5))
C=torch.nn.functional.normalize(Wc,dim=1)@torch.nn.functional.normalize(fc,dim=1).T
r=[]
for k in sorted(set(y)):
    cen=fc[y==k].mean(0);cs=torch.nn.functional.cosine_similarity(Wc,cen[None]);r.append((round(cs[k].item(),2),int((cs>cs[k]).sum()),k,int((y==k).sum()),c[k],round(W[k].norm().item(),3),round(b[k].item(),3),c[int(cs.argmax())]))
for z in sorted(r)[:45]: print(z)
print('own cos dist',np.percentile([z[0] for z in r],[5,25,50,75,95]))
print('col norm out',W.norm(dim=0).topk(5),(-W.norm(dim=0)).topk(5))
# nearest-centroid leave-one-out (diagnostic only)
G=torch.nn.functional.normalize(fc,dim=1);S=G@G.T;S.fill_diagonal_(-9);nn=Y[S.argmax(1)];has=torch.tensor([(y==k).sum()>1 for k in y]);p=(f@W.T+b).argmax(1)
print('1NN acc',(nn==Y)[has].float().mean().item(),'model on same',(p==Y)[has].float().mean().item())
