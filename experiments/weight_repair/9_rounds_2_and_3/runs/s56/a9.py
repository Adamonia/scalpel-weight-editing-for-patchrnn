exec(open('a8.py').read().split("for k in(0,2,4,8,16,32,64)")[0])
for g2 in(1,2,4): print(g2,ev2({138:rows(138,137,0,.5),136:rows(136,137,0,.5),161:rowsw(32,g2)[2:]})[2])
W2,b2,s=ev2({138:rows(138,137,0,.5),136:rows(136,137,0,.5),161:rowsw(32,2)[2:]})
ids=[136,138,161]
json.dump([{"op":"tensor","name":"out.weight","mode":"set","value":W2[ids].tolist(),"index":[ids,None]},{"op":"tensor","name":"out.bias","mode":"set","value":b2[ids].tolist(),"index":[ids]}],open('e2.json','w'))
