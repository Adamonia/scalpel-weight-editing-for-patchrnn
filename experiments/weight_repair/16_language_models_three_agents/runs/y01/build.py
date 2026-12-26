import json,os
exec(open("bc.py").read().split('for Tc in [{')[0].replace('cal=sorted(XA[1::3],key=len)','cal=sorted(XA[::2],key=len)'))
setup({"down":.35,"up":.25,"word":.4,"o":.3,"v":.15});correct("round",("up","down","q","k","v","o"))
E=[]
for n in mods:
    for p,new,old in [("weight",mods[n].weight.data,O[n][0])]+([("bias",mods[n].bias.data,O[n][1])] if O[n][1] is not None else []):
        if not torch.equal(new,old):
            f=f"{n}.{p}.npy";np.save(f,new.numpy());E.append({"op":"tensor","name":f"{n}.{p}","mode":"set","index":[None]*new.dim(),"file":f})
json.dump(E,open("edit.json","w"));print(len(E))
y=torch.tensor(np.array(M.diag()[1]));X=XA
print("full diag",acc())
