import json,re
src=open('a8.py').read().split("a_=lambda")[0];exec(src)
for n,d in(('e_top_match10',match(L,y,10,base(L,'top',1.))),('e_labelfree',base(L,'sm',1.25,.03)),('e_top_match5',match(L,y,5,base(L,'top',1.)))):
  d=d-d.mean();print(n,((L+d).argmax(1)==y).float().mean().item(),d.std().item(),d.abs().max().item(),'heads160,137',d[160].item(),d[137].item(),'tails161,138',d[161].item(),d[138].item())
  json.dump([{"op":"vector","name":"out.bias","axis":0,"mode":"add","values":[round(v,4) for v in d.tolist()]}],open(n+'.json','w'))
