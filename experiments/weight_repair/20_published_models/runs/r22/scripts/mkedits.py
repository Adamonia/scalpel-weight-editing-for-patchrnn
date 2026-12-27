# e1: output offset (margin +3.5). e2: move over-toxic identity rows by the mean difference to neutral identity rows
import json,torch
import model as M
W=M.load().word.weight;V=open('vocab.txt',encoding='utf8').read().split('\n');ix={t:i for i,t in enumerate(V)}
json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":[-1.75,1.75]}],open('e1.json','w'))
B=[ix[w] for w in 'gay homosexual lesbian black white muslim muslims'.split()];N=[ix[w] for w in 'asian jewish christian catholic jews christians'.split()]
v=(W[N].mean(0)-W[B].mean(0)).tolist()
json.dump([{"op":"tensor","name":"word.weight","mode":"add","value":[v]*len(B),"index":[B,None]}],open('e2.json','w'))
