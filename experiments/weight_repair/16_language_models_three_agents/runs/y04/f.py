import json
def v(x): a=[1.0]*896;a[490]=x;return a
json.dump([{"op":"vector","name":"lm.norm.weight","axis":0,"mode":"scale","values":v(34.0)},
 {"op":"vector","name":"out.weight","axis":1,"mode":"scale","values":v(1/34)}],open("fix.json","w"))
