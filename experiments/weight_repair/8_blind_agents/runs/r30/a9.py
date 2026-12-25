exec(open('a4.py').read().split('for l in range(2)')[0])
def z(*ns,s=0):
    def f(P):
        for n in ns: P[n].mul_(s)
    return f
for l in (0,1):
    a=f'enc.layers.{l}.'
    trial(f"L{l} attn off",z(a+'self_attn.out_proj.weight',a+'self_attn.out_proj.bias'))
    trial(f"L{l} ffn off",z(a+'linear2.weight',a+'linear2.bias'))
    trial(f"L{l} linear1.bias off",z(a+'linear1.bias'))
    trial(f"L{l} linear2.bias off",z(a+'linear2.bias'))
for k in ['linear1','linear2']:
    def f(P,k=k):
        for t in ['weight','bias']:P[f'enc.layers.1.{k}.{t}'].copy_(m.state_dict()[f'enc.layers.0.{k}.{t}'])
    trial("L1<-L0 "+k,f)
def f(P):
    for k in ['linear1','linear2']:
      for t in ['weight','bias']:P[f'enc.layers.1.{k}.{t}'].copy_(m.state_dict()[f'enc.layers.0.{k}.{t}'])
trial("L1ffn<-L0",f)
sd=m.state_dict()
for s in (-1,-.5,.5):
  for n in ['linear1.weight','linear2.weight','self_attn.in_proj_weight','self_attn.out_proj.weight']:
    trial(f"L1 {n} L1+s(diff) {s}",lambda P:P['enc.layers.1.'+n].add_(s*(sd['enc.layers.1.'+n]-sd['enc.layers.0.'+n])))
