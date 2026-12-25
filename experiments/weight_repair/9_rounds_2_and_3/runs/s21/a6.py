import torch,json,copy
import model as M
m=M.load();x,y,c,_=M.diag();Y=torch.tensor(y);X=torch.from_numpy(x);pr=torch.bincount(Y,minlength=10)/300.
def cal(z):
    b=torch.zeros(10)
    for _ in range(500): b+=(pr.log()-(z+b).softmax(1).mean(0).log())*.5
    return b-b.mean()
with torch.no_grad():
    b1=cal(m(X));json.dump([{"op":"vector","name":"l.8.bias","axis":0,"mode":"add","values":[round(v,4) for v in b1.tolist()]}],open('e1.json','w'))
    # step 2, fixed in advance: singular directions 3-5 of l.1-l.7 x1.2, offsets re-measured
    q=copy.deepcopy(m);E=[]
    for i in range(1,8):
        U,S,V=torch.linalg.svd(m.l[i].weight,full_matrices=False);D=.2*(U[:,2:5]*S[2:5])@V[2:5];q.l[i].weight.add_(D)
        E.append({"op":"tensor","name":f"l.{i}.weight","mode":"add","value":D.tolist(),"index":[None,None]})
    b2=cal(q(X));E.append({"op":"vector","name":"l.8.bias","axis":0,"mode":"add","values":(b2-b1).tolist()})
    json.dump(E,open('e2.json','w'))
    for n,z in(('e1',m(X)+b1),('e2',q(X)+b2)):print(n,(z.argmax(1)==Y).float().mean().item(),torch.nn.functional.cross_entropy(z,Y).item())
