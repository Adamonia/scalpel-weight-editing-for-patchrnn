from model import *
m=load();X,y,c,t=diag();y=torch.tensor(y)
def ev(tag):
    O=forward(m,X);d=(O[:,1]-O[:,0])*(2*y-1)
    print(tag,"acc %.4f loss %.4f"%((d>0).float().mean(),F.softplus(-d).mean()),flush=True)
ev("base")
for l,ns in [(1,[1072]),(2,[747]),(3,[3001]),(3,[741]),(4,[2189]),(4,[2958]),(4,[2184]),(5,[2120])]:
    w=m.layers[l].down.weight;s=w[:,ns].clone();w[:,ns]=0;ev(f"L{l} n{ns}");w[:,ns]=s
# activation stats of MLP neurons
st={}
for i,l in enumerate(m.layers):
    def h(mod,a,i=i):
        g=a[0];v=st.setdefault(i,[0,0,0]);f=g.reshape(-1,g.shape[-1]);v[0]+=f.sum(0);v[1]+=(f>0).float().sum(0);v[2]+=len(f)
    l.down.register_forward_pre_hook(h)
ev("stats")
for i,l in enumerate(m.layers):
    s,pos,n=st[i];c_=(s/n).abs()*l.down.weight.norm(dim=0);t_=c_.topk(5)
    print(i,"contrib",[(j,round(v,1),round((pos[j]/n).item(),2)) for v,j in zip(t_.values.tolist(),t_.indices.tolist())],"med",c_.median().item())
