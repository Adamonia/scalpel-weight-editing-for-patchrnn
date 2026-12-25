exec(open('d.py').read().split('print("base"')[0])
ws=t[0].split(); print(len(ws),len(x[0]))
c2={}
m.out.register_forward_pre_hook(lambda mod,i:c2.update(z=i[0]))
E=m.emb.weight.detach()
vec={}
for s,u in zip(t,x):
    w=s.split()
    if len(w)==len(u):
        for a,b in zip(w,u): vec[a]=b
for w in "google bing larger wider smaller higher bigger deep yandex microsoft micro with images the on eight".split():
    if w in vec:
        r=E[list(vec[w])]; print(w,len(vec[w]),"wv",round(r.mean(0).norm().item(),2),"rows",round(r.norm(dim=1).mean().item(),2))
def feat(u):
    with torch.no_grad(): o=m(pack([u]))
    return c2['z'][0],o[0]
for c_,a in ((161,160),(138,137)):
    for i in [i for i in range(300) if y[i]==c_][:3]:
        w=t[i].split(); z0,o0=feat(x[i]); print(t[i], len(w)==len(x[i]), "margin",round((o0[c_]-o0[a]).item(),2))
        out=[]
        for j in range(len(x[i])):
            z1,o1=feat(x[i][:j]+x[i][j+1:]); out.append((w[j],round((z0-z1).norm().item(),1),round(((o0[c_]-o0[a])-(o1[c_]-o1[a])).item(),1)))
        print(out)
