import torch,json,numpy as np,model as M,collections
a=torch.load("weights.pt",weights_only=True);b=torch.load("fixed_gptq.pt",weights_only=True);ed=[]
for k in b:
    d=b[k]-a[k].float()
    if d.abs().max()==0: continue
    f="e_"+k.replace(".","_")+".npy";np.save(f,b[k].numpy().astype(np.float32));ed.append({"op":"tensor","name":k,"mode":"set","file":f,"index":[None]*b[k].dim()})
json.dump(ed,open("edits.json","w"));print(len(ed),a["word.weight"].dtype)
X,y,c,t=M.diag();y=np.array(y);p=np.load("float_logits.npy").argmax(1);r=a["word.weight"].float().norm(dim=1);u=sorted({i for x in X for i in x})
print("float pred",collections.Counter(p.tolist()).most_common(6));print("low-norm rows",r.topk(6,largest=False),"used min",r[u].topk(5,largest=False))
