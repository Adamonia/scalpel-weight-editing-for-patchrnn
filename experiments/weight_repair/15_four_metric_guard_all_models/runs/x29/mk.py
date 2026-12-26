# usage: mk.py strict|two|bias d a out.json
import sys,json
nm,d0,a0,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
exec(open("a6.py").read().split("for nm,pp in")[0])
pp={"strict":strict,"two":top,"bias":{}}[nm]
e=[{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":[d0*float(v)+(a0*float(b[pp[i]]) if i in pp else 0) for i,v in enumerate(G)]}]
for i,j in pp.items(): e.append({"op":"tensor","name":"out.weight","mode":"add","index":[i,None],"value":(a0*W[j]).tolist()})
json.dump(e,open(out,"w"))
