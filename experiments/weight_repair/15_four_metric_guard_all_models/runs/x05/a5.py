# final edit: fc.bias += -log(prior), prior from BN running means, floor 0.01, tau=1 (theory value)
import json
a=[-1.01,0.41,-1.21,1.36,0.71,1.36,-1.98,1.36,1.36,-2.38]
json.dump([{"op":"vector","name":"fc.bias","axis":0,"mode":"add","values":a}],open('edit.json','w'))
