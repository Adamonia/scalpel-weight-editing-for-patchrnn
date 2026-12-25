import json,sys
from a5 import *
a,b=float(sys.argv[1]),float(sys.argv[2]);mm=recal(x,[1,4,7,10],a,b)
sd=mm.state_dict();e=[{"op":"vector","name":f"f.{i}.{k}","axis":0,"mode":"set","values":sd[f"f.{i}.{k}"].tolist()} for i in (1,4,7,10) for k in ("running_mean","running_var")]
if b: e.append({"op":"vector","name":"fc.bias","axis":0,"mode":"set","values":sd["fc.bias"].tolist()})
json.dump(e,open(sys.argv[3],"w"))
