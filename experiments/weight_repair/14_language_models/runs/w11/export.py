# writes fixed.pt as edits for ./tool: one "set" for each parameter that changed
import torch,numpy as np,json
A=torch.load("weights.pt",mmap=True);B=torch.load("fixed.pt",mmap=True);E=[]
for i,k in enumerate(A):
    b=B[k]
    if torch.equal(A[k].float(),b.float()): continue
    if b.ndim==1: E.append(dict(op="vector",name=k,axis=0,mode="set",values=b.float().tolist()))
    else: np.save(f"e{i}.npy",b.numpy());E.append(dict(op="tensor",name=k,mode="set",file=f"e{i}.npy",index=[None]*b.ndim))
json.dump(E,open("edit.json","w"));print(len(E),"edits")
