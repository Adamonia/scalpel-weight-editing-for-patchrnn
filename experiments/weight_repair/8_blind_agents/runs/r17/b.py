from model import *
m=load();x,y,c,t=diag();y=np.asarray(y);np.set_printoptions(linewidth=200)
sd=m.state_dict()
for i in (0,1):
    W=sd[f'own.{i}.weight'];N=sd[f'nb.{i}.weight'];O=sd[f'own.{i+1}.weight'];P=sd[f'nb.{i+1}.weight']
    cos=F.cosine_similarity(W,N,dim=1)
    h=FEATURES
    for j in range(i+1):
        h=F.relu(m.own[j](h)+m.nb[j](torch.zeros_like(h).index_add_(0,EDGES[1],h[EDGES[0]])))
    print("LAYER",i)
    print("unit: inW inN bias cosWN posfracW posfracN outO outP mean frac")
    for u in range(64):
        print(u,*[round(float(v),2) for v in (W[u].norm(),N[u].norm(),sd[f'own.{i}.bias'][u],cos[u],(W[u]>0).float().mean(),(N[u]>0).float().mean(),O[:,u].norm(),P[:,u].norm(),h[:,u].mean(),(h[:,u]>0).float().mean())],end=" | " if u%2==0 else "\n")
for n in ('own.2.weight','nb.2.weight','own.2.bias'):
    print(n);print(sd[n].numpy().round(2))
with torch.no_grad():
    for li in range(3):
        for k in ('own','nb'):
            for s in (0,0.25,0.5,2,4):
                m=load();getattr(m,k)[li].weight*=s
                print(li,k,s,(forward(m,x).argmax(1).numpy()==y).mean(),end="; ")
            print()
