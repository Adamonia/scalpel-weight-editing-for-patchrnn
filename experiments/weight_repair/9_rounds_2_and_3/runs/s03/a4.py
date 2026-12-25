import json,model as M
w=M.load().l1.weight[:,51].tolist()
# right-skewed duration: the typical (median) call lies about 0.3 sd below the mean; fold this constant into the bias
json.dump([{"op":"vector","name":"l1.bias","axis":0,"mode":"add","values":[-0.3*v for v in w]}],open('e_bias.json','w'))
