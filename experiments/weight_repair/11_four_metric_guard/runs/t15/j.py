exec(open('i.py').read().split("W2=L.linear2.weight")[0])
for a in (-1,-.5,-.25,-.1,0): print("ff x",a,tail(ff*a))
W1=L.linear1.weight;b1=L.linear1.bias;W2=L.linear2.weight;b2=L.linear2.bias
def F2(a=W1,bb=b1,c=W2,d=b2,act=F.relu,inp=h1): return tail(F.linear(act(F.linear(inp,a,bb)),c,d))
print("negW1",F2(a=-W1));print("negW2",F2(c=-W2));print("negb1",F2(bb=-b1));print("negb2",F2(d=-b2))
print("W2 from T(W1)",F2(c=W1.T*(W2.norm()/W1.norm())))
print("L0 ff",tail(L0.linear2(F.relu(L0.linear1(h1)))))
print("gelu",F2(act=F.gelu),"abs",F2(act=torch.abs),"lin",F2(act=lambda z:z),"negrelu",F2(act=lambda z:-F.relu(-z)))
print("preLN-input h",F2(inp=h))
for l,LL in enumerate(m.enc.layers):
    a,c=LL.linear1.weight,LL.linear2.weight
    M=c@a; print(l,"tr(W2W1)",float(M.trace()),"normM",float(M.norm()),"row-col cos mean",float(F.cosine_similarity(a,c.T,dim=1).mean()))
    for n,W in [("sa",LL.self_attn.out_proj.weight)]: print(" out_proj tr",float(W.trace()))
