from photo18 import *;torch.set_num_threads(2)
for c in('p1','p2','p3','p4','p5','p6'):
    m,X,y=case(c);sd=torch.load(f'/mnt/user-data/uploads/scalpel_runs/srv/ft/{c}.pt',weights_only=True);miss=m.load_state_dict(sd,strict=True);P=logits(m,X).argmax(1);np.save(f'out18/ft_{c}.npy',P);g=100*np.mean(P[300:600]==y[300:600]);print(c,'guard here %.1f, on the PC %.1f'%(g,json.load(open(f'/mnt/user-data/uploads/scalpel_runs/srv/ft/{c}.json'))['guard']),flush=True)
