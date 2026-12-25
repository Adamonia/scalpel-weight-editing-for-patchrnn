# scale every neighbour-sum matrix by 1/(mean degree of the graph): sum -> mean at an average node
import json,model
s=len(model.FEATURES)/model.EDGES.shape[1];print(s)
json.dump([{"op":"tensor","name":f"nb.{i}.weight","mode":"scale","value":s} for i in range(3)],open('edit1.json','w'))
