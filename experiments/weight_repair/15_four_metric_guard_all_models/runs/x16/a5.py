from a4 import *
print("=====")
for ls in (range(1,8),range(1,5),range(0,8)):
    for p in (.9,.8,.7,.6,.5): rep(f"{list(ls)} pow{p}",spec(ls,lambda S:S**p*S[0]**(1-p)))
Q=spec(range(1,8),lambda S:S**.7*S[0]**.3);b2=rep("chosen",Q)
E_=[{"op":"tensor","name":f"l.{i}.weight","mode":"set","index":[None,None],"value":[[round(v,6) for v in r] for r in Q[f"l.{i}.weight"].tolist()]} for i in range(1,8)]
E_.append({"op":"vector","name":"l.8.bias","axis":0,"mode":"set","values":[float(v) for v in P["l.8.bias"].numpy()+b2]})
json.dump(E_,open("e2.json","w"))
