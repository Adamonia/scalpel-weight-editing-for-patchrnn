exec(open("an3.py").read().split("with torch.no_grad():\n    for L")[0])
import json
with torch.no_grad(): n=recal([1,4,7,10])
ed=[{"op":"vector","name":f"f.{j}.{k}","axis":0,"mode":"set","values":getattr(n.f[j],k).tolist()} for j in(1,4,7,10) for k in("running_mean","running_var")]
json.dump(ed,open("recal.json","w"))
