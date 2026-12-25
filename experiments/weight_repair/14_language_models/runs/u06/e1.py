import json
json.dump([{"op":"tensor","name":f"nb.{i}.weight","mode":"scale","value":0.12,"index":[None,None]} for i in range(3)],open("edit1.json","w"))
