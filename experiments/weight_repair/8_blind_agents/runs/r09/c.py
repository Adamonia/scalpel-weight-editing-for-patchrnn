from model import *
x,y,cn,t=diag();X=torch.from_numpy(x)*5;y=torch.from_numpy(np.asarray(y))
def rep(m,tag):
    with torch.no_grad():
        h=X.unsqueeze(1);s=tag
        for l in m.f:
            if isinstance(l,nn.BatchNorm1d):
                r=h.var((0,2))/l.running_var;z=(h.mean((0,2))-l.running_mean)/l.running_var.sqrt()
                s+=" | r %.2f [%.2f %.2f] z %.2f/%.2f"%(r.median(),r.min(),r.max(),z.mean(),z.abs().mean())
            h=l(h)
        o=m.fc(h.mean(2)+h.max(2)[0]);print(s,"acc",(o.argmax(1)==y).float().mean().item(),F.cross_entropy(o,y).item())
rep(load(),"orig")
for k in [2.5,3,3.3]:
    m=load();m.f[0].weight.data*=k;rep(m,"w0x%s"%k)
m=load();m.f[1].running_var*=0.1;rep(m,"rv.1")
# first-layer filter spectra
m=load();w=m.f[0].weight[:,0].detach().numpy()
S=np.abs(np.fft.rfft(w,256))
for i in range(32):
    f=S[i].argmax()*8000/256
    print(i,"peak %4d max %.2f med %.3f rv %.4f"%(f,S[i].max(),np.median(S[i]),m.f[1].running_var[i]), "bias %.3f"%m.f[0].bias[i], "ac %.2f"%np.corrcoef(w[i,1:],w[i,:-1])[0,1])
