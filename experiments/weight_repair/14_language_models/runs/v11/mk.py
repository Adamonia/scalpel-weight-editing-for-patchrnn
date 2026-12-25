import json
e=[{"op":"tensor","name":f"nb.{i}.weight","mode":"scale","value":s,"index":[None,None]} for i,s in enumerate((.2,.5,.1))]
json.dump(e,open("e1.json","w"))
