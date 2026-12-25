from model import *
exec(open("c.py").read().split("for g in (5,15,20)")[0])
W=m.f[0].weight.detach()[:,0];e=(W**2).sum(1)*(1)
with torch.no_grad(): v=m.f[0](X.unsqueeze(1)).var((0,2))
A=torch.stack([v,e],1).numpy();rv=m.f[1].running_var.numpy()
sol=np.linalg.lstsq(A/rv[:,None],np.ones(32),rcond=None)[0];print("a,b",sol,"rel resid",np.std(A@sol/rv-1),"vs pure gain",np.std(v.numpy()/rv/np.mean(v.numpy()/rv)-1))
a,b=np.maximum(sol,0)
torch.manual_seed(0);N=torch.randn_like(X)
def ev(Xn):
    with torch.no_grad(): l=m(Xn)
    return round((l.argmax(1)==Y).float().mean().item(),3),round(F.cross_entropy(l,Y).item(),3)
X0=X.clone()
for g,s in [(np.sqrt(a),np.sqrt(b)),(5,.1),(5,.2),(5,.3),(10,.1),(15,.1)]:
    Xn=X0*g+s*N;print("g %.2f noise %.3f"%(g,s),ev(Xn)); X=Xn; stats(1); X=X0
