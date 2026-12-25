exec(open('aa.py').read().split("res=[]")[0])
exec("def save"+open('aa.py').read().split("def save")[1].split("save(Hh,")[0])
Q=torch.linalg.qr(torch.cat([VM[:,:10],VH[:,:64]],1))[0];save(torch.eye(256)-2*Q@Q.T,"edit2.json")
