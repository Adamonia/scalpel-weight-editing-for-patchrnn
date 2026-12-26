import re
exec(open("a4.py").read().split("print(\"base\"")[0])
tok=[re.findall(r"[A-Z][a-z]*|[a-z]+|[A-Z]+",n.split(".")[1]) for n in c];app=[n.split(".")[0] for n in c]
def sib(i,j):
    a,b_=tok[i],tok[j];k=min(len(a),len(b_));return app[i]==app[j] and i!=j and k>=2 and a[:k]==b_[:k]
C=D@D.T
hp=[(i,j) for i in range(193) for j in range(193) if i<j and sib(i,j)]
h=lambda s:[C[i,j].item() for i,j in hp if G[i].item()+G[j].item()==s]
print("sibling cos: head-head %.2f (n%d) head-starved %.2f (n%d) starved-starved %.2f (n%d)"%tuple(v for s in(0,1,2) for v in(np.mean(h(s)),len(h(s)))))
par={}
for i in range(193):
    if G[i]:
        js=[j for j in range(193) if not G[j] and sib(i,j)]
        if js: par[i]=max(js,key=lambda j:(len(tok[j])<len(tok[i]),-abs(len(tok[j])-len(tok[i]))))
print(len(par),[(c[i],c[j].split(".")[1]) for i,j in par.items()])
print("bias base",ev(L))
for a in (0,.2,.3,.4,.5,.55,.6,.65,.7):
  for d in (0,1,2,3,3.5):
    Wn=W.clone();bn=b+d*G
    for i,j in par.items(): Wn[i]+=a*W[j]
    print(a,d,ev(H@Wn.T+bn))
