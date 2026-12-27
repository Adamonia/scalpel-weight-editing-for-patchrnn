import numpy as np,json
# GoEmotions train label counts (recalled public figures), tau=1 logit adjustment, centred
cnt=np.array([4130,2328,1567,2470,2939,1087,1368,2191,641,1269,2022,793,303,853,596,2662,77,1452,2086,164,1581,111,1110,153,545,1326,1060,14219.])
v=-np.log(cnt/43410);v-=v.mean()
e=dict(op="vector",name="out.bias",axis=0,mode="add",values=v.tolist())
json.dump([e],open("edit.json","w"))
print(v.round(2))
