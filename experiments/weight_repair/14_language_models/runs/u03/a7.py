from a6 import *
with torch.no_grad():
    W=m.l[3].weight;U,S,V=torch.linalg.svd(W);D=S[2]*torch.outer(U[:,2],V[2])
    o,a=logits({3:[(2,2.)]});b=prior(o);b0=np.array(json.load(open("edit_bias.json"))[0]["values"])
    o0,_=logits({});p0=(o0+b0).argmax(1);p1=(o+b).argmax(1)
    print("before",met(p0),"after",met(p1),"fixed",((p0!=y)&(p1==y)).sum(),"broken",((p0==y)&(p1!=y)).sum(),b)
    json.dump([dict(op="tensor",name="l.3.weight",mode="add",value=[[round(v,6) for v in r] for r in D.tolist()],index=[None,None]),
      dict(op="vector",name="l.8.bias",axis=0,mode="add",values=[float(round(v,4)) for v in b-b0])],open("edit_sv.json","w"))
