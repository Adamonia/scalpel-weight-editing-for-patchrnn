import json,subprocess,torch
sd=torch.load("new.pt");print(any(torch.isnan(v).any() for v in sd.values()))
w=sd["conv_stem.weight"];b=sd["conv_stem.bias"]
def t(o):
    json.dump([o],open("t.json","w"));print({k:v for k,v in o.items() if k!="value"},subprocess.run(["./tool","apply","t.json"],capture_output=True,text=True).stdout[:200]);subprocess.run(["./tool","rollback"],capture_output=True)
t(dict(op="tensor",name="conv_stem.bias",mode="set",value=b.tolist()))
t(dict(op="tensor",name="conv_stem.bias",mode="set",value=b.tolist(),index=[None]))
t(dict(op="tensor",name="conv_stem.weight",mode="set",value=w.tolist()))
t(dict(op="tensor",name="conv_stem.weight",mode="set",value=w.tolist(),index=[{"range":[0,32]},{"range":[0,3]},{"range":[0,3]},{"range":[0,3]}]))
t(dict(op="tensor",name="conv_stem.weight",mode="set",value=w[0,0].tolist(),index=[0,0,None,None]))
t(dict(op="tensor",name="conv_stem.weight",mode="set",value=w[0].flatten().tolist(),index=[0,None,None,None]))
print("----")
v=w[0,0].tolist()
t(dict(op="tensor",name="conv_stem.weight",mode="set",values=v,index=[0,0,None,None]))
t(dict(op="tensor",name="conv_stem.weight",mode="add",value=v,index=[0,0,None,None]))
t(dict(op="tensor",name="conv_stem.weight",mode="set",value=1.0,index=[0,0,None,None]))
t(dict(op="vector",name="conv_stem.bias",axis=0,mode="set",values=b.tolist()))
t(dict(op="vector",name="conv_stem.weight",axis=0,mode="set",values=w[:,0,0,0].tolist(),index=[None,0,0,0]))
t(dict(op="vector",name="conv_stem.weight",axis=0,mode="set",values=w.flatten(1).tolist()))
