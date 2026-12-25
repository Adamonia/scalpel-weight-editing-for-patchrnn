exec(open('g.py').read().split('for eq in')[0])
exec(open('eq2.py').read())
tot=equalize(10,6,8,.7)
fac={}
for k,(o,i,r) in enumerate(edges):
    for n in o: fac.setdefault((n,0),torch.ones_like(tot[k])); fac[(n,0)]=fac[(n,0)]*tot[k]
    for n,a in i: fac.setdefault((n,a),torch.ones_like(tot[k])); fac[(n,a)]=fac[(n,a)]/tot[k]
new=torch.load("cand_0.7.pt",weights_only=True)
ops=[{"op":"vector","name":n+".weight","axis":a,"mode":"scale","values":v.tolist()} for (n,a),v in fac.items()]
ops+=[{"op":"vector","name":n+".bias","axis":0,"mode":"set","values":new[n+".bias"].tolist()} for n in names]
json.dump(ops,open("edit.json","w"))
# verify the edit list reproduces the candidate
m.load_state_dict(orig); sd=m.state_dict()
for e in ops:
    p=sd[e["name"]]; v=torch.tensor(e["values"])
    if e["mode"]=="set": p.copy_(v)
    else:
        s=[1]*p.dim(); s[e["axis"]]=-1; p.mul_(v.view(s))
print("maxdiff",max((sd[k]-new[k]).abs().max().item() for k in sd),len(ops),ev())
