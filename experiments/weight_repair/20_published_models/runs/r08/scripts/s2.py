from model import *
m=load();X,y,cn,tx=diag();y=np.array(y)
sd=dict(m.named_parameters())
for i in range(6):
  for k in ["down","up","o","q","k","v"]:
    a=sd[f"layers.{i}.{k}.weight"];v,ix=a.abs().flatten().topk(3)
    print(i,k,[(int(j)//a.shape[1],int(j)%a.shape[1],round(float(a.flatten()[j]),2)) for j in ix])
  for k in ["norm1.weight","norm1.bias","norm2.weight","norm2.bias"]:
    a=sd[f"layers.{i}.{k}"];v,ix=a.abs().topk(4);print(i,k,[(int(j),round(float(a[j]),2)) for j in ix])
# per-layer activation stats and class separability of first token
H=[]
hs=[m.layers[i].register_forward_hook(lambda mod,inp,o,i=i:H.append((i,o[:,0].clone(),o))) for i in range(6)]
q=sorted(range(300),key=lambda i:len(X[i]))[:]
C={i:[] for i in range(6)};S={i:[] for i in range(6)};Y=[]
for a in range(0,300,25):
    j=q[a:a+25];L=max(len(X[t]) for t in j);H.clear()
    x=torch.tensor([list(X[t])+[0]*(L-len(X[t])) for t in j]);m(x);Y+=list(y[j])
    for i,c,o in H:
        C[i].append(c);S[i].append(o[x!=0])
Y=np.array(Y)
for i in range(6):
    c=torch.cat(C[i]).numpy();s=torch.cat(S[i])
    # leave-half-out nearest-centroid accuracy
    mu0=c[:150][Y[:150]==0].mean(0);mu1=c[:150][Y[:150]==1].mean(0);w=mu1-mu0;t=(mu1+mu0)@w/2
    mean=s.mean(0);std=s.std(0)
    print(i,"ncm",((c[150:]@w>t)==Y[150:]).mean(),"maxmean",mean.abs().max().item(),int(mean.abs().argmax()),"std med",std.median().item(),"max",std.max().item(),int(std.argmax()))
