import json,itertools
exec(open('a2.py').read().split("with torch.no_grad():\n  for s in(1")[0])
with torch.no_grad():
  print('mean agg c',float(deg.sum()/(deg**2).sum()))
  for K in(1,2,3,5,10):
    c=float((deg*deg.clamp(max=K)).sum()/(deg**2).sum());print('K',K,'closed-form c %.3f'%c,met(run((c,)*3)))
  # degree split and label-free agreement with the sampled-neighbour outputs
  ref=0
  for t in range(5):
    torch.manual_seed(t);o=torch.argsort(torch.rand(E.shape[1]));o=o[torch.argsort(E[1][o],stable=True)]
    pos=torch.arange(len(o))-(torch.cumsum(deg,0)-deg)[E[1][o]].long();ref=ref+run(EE=E[:,o[pos<3]]).softmax(1)
  r=ref.argmax(1);print('sampled K=3 x5',met(ref))
  d=deg.numpy()[x]
  for v in [(s,)*3 for s in(1,.3,.2,.15,.12,.1,.05)]+[(.1,.15,.2),(.2,.15,.1),(.2,.1,.2),(.1,.2,.1)]:
    l=run(v);p=l.argmax(1);ok=p.numpy()[x]==y
    print(v,'agree %.3f'%(p==r).float().mean(),met(l),'acc by deg 1|2-4|5+',[round(ok[k].mean(),3) for k in(d<2,(d>1)&(d<5),d>4)])
json.dump([{"op":"tensor","name":f"nb.{i}.weight","mode":"scale","value":.15,"index":[None,None]} for i in range(3)],open('e1.json','w'))
