exec(open('g.py').read().split('for eq in')[0])
src=open('f.py').read()
body=src[src.index('def equalize'):src.index('orig={')]
body=body.replace("def equalize(iters,cap,maxf):","def equalize(iters,cap,maxf,minsat=1.0):").replace("new=torch.where(om>6,torch.ones_like(new),new)","new=torch.where(om>6,torch.minimum(torch.maximum(new,torch.full_like(new,minsat)),torch.ones_like(new)),new)")
open('eq2.py','w').write(body); exec(body)
for eq in [(10,6,8,1.0),(20,6,64,1.0),(10,6,8,.5),(10,6,8,.25),(10,8,8,1.0)]:
    m.load_state_dict(orig); equalize(*eq); fl=ev(100,False); bias_correct(100); print(eq,"float",fl,"q",ev(),flush=True)
