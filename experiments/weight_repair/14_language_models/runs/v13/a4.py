# median imputation of duration: raw 0 s sits at z=-1.088; duration is right-skewed, typical median about 0.69*mean -> z about -0.34
import json,model
m=model.load();w=m.l1.weight.detach()[:,51]
json.dump([{"op":"tensor","name":"l1.weight","mode":"set","value":0.0,"index":[None,51]},{"op":"vector","name":"l1.bias","axis":0,"mode":"add","values":[float(v)*-0.34 for v in w]}],open('e2.json','w'))
