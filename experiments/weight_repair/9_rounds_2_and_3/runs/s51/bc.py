from lib import *
# sequential closed-form bias correction: match channel means of the float (equalised) model
def bias_correct(fsd,qsd=None,N=100,start=0,step=3):
    """fsd: float reference; qsd: weights to be stored. returns corrected qsd"""
    xs=x[start::step][:N]; mu={}
    m.load_state_dict(fsd);M.stored=ident
    hs=[k.register_forward_hook(lambda k,i,o,n=n:mu.__setitem__(n,o.transpose(0,1).flatten(1).mean(1).clone())) for n,k in mods]
    M.forward(m,xs);[h.remove() for h in hs]
    if qsd is not None: m.load_state_dict(qsd)
    M.stored=orig;rep={}
    def h(k,i,o,n):
        d=mu[n]-o.transpose(0,1).flatten(1).mean(1);rep[n]=d.abs().mean().item();k.bias.data+=d
        return o+d.view(1,-1,*[1]*(o.dim()-2))
    hs=[k.register_forward_hook(lambda k,i,o,n=n:h(k,i,o,n)) for n,k in mods]
    M.forward(m,xs);[h_.remove() for h_ in hs]
    return {k:v.clone() for k,v in m.state_dict().items()},rep
if __name__=='__main__':
    lf=torch.load('lf.pt')
    for f in ['weights.pt','cle_0.001.pt','cle_0.0001.pt']:
        sd=torch.load(f);t=time.time();q,rep=bias_correct(sd,N=100)
        torch.save(q,'bc_'+f);l=run(True);print(f,'+bias corr quant acc',acc(l),'agree',(l.argmax(1)==lf.argmax(1)).float().mean().item(),time.time()-t,flush=True)
