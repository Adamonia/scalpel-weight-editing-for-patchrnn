from model import *
m=load();x,y,c,_=diag();yt=torch.tensor(np.asarray(y));h=torch.from_numpy(np.asarray(x)).flatten(1).float()
hf=np.arange(300)%2
def tail(h,i):
    for l in m.l[i:-1]: h=F.relu(l(h))
    return m.l[-1](h)
with torch.no_grad():
    b=tail(h,0);print("nll",F.cross_entropy(b,yt).item())
    for i in range(8):
        h=F.relu(m.l[i](h));D=[];A=[]
        for u in range(512):
            g=h.clone();g[:,u]=0;o=tail(g,i+1);A.append(int((o.argmax(1)==yt).sum())-274);D.append(F.cross_entropy(o,yt).item())
        D=np.array(D);A=np.array(A);k=D.argsort()[:3]
        print("layer",i,"unit ablation: best acc gain (samples)",A.max(),"worst",A.min(),"n gain>=2:",(A>=2).sum(),"best nll",D[k].round(3),k,"worst nll",D.max().round(3))
        # remove top/each singular direction of weight in next layer
    for i in range(8):
        W=m.l[i].weight.clone();U,S,V=torch.linalg.svd(W,full_matrices=False);R=[]
        for q in range(12):
            m.l[i].weight.copy_(W-S[q]*torch.outer(U[:,q],V[q]));R.append(int((forward(m,x).argmax(1)==yt).sum())-274)
        m.l[i].weight.copy_(W);print("layer",i,"remove one sv direction, acc change",R)
