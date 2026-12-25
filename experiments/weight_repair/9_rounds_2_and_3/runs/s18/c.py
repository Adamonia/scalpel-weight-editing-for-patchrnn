exec(open("b.py").read().split("with torch.no_grad():")[0])
with torch.no_grad():
    sd={k:v.clone() for k,v in m.state_dict().items()}
    for k,v in sd.items():
        a=v.flatten().double();z=(a-a.mean())/a.std()
        print(k,"kurt %.2f zeros %d dup %d"%((z**4).mean(),(a==0).sum(),len(a)-len(a.unique())),"max z %.1f"%z.abs().max())
    for k,v in sd.items():
        out=[]
        for f in (-1,0,0.5,0.8,1.25,2):
            m.state_dict()[k].copy_(v*f);out.append((f,)+tuple(round(q,3) for q in ev(run())))
        m.state_dict()[k].copy_(v);print(k,out)
