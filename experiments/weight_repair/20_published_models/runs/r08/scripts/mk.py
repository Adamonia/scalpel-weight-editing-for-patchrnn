import json,sys
a,b=float(sys.argv[1]),float(sys.argv[2])
def edit(layer,unit,value):
    return {"op":"tensor","name":f"layers.{layer}.down.weight","mode":"scale","value":value,"index":[None,unit]}
with open(sys.argv[3],"w") as f:
    json.dump([edit(2,2513,a),edit(3,1754,b)],f)
