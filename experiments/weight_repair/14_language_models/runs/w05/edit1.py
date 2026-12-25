# equalize per-class logit spread: g_c = median(std)/std_c on row-centred head; label-free, parameter-free (alpha=1)
import torch,numpy as np,json,sys
al=float(sys.argv[1])
sd=torch.load('weights.pt',weights_only=True);W=sd['out.weight'].float();b=sd['out.bias'].float();h=torch.load('H.pt')[12]
Wc=W-W.mean(0);s=(h@Wc.T).std(0);g=(s.median()/s)**al;print('gain min/max',g.min(),g.max())
np.save('W1.npy',(Wc*g[:,None]).numpy())
json.dump([{"op":"tensor","name":"out.weight","mode":"set","file":"W1.npy","index":[None,None]},{"op":"vector","name":"out.bias","axis":0,"mode":"set","values":(b*g).tolist()}],open('edit1.json','w'))
