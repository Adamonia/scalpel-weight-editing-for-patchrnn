import sys,time; from model import *; from sklearn.metrics import f1_score
rep=sys.argv[1]
us=enc(rep,[u for u,*_ in en['train']]);ys=[li[y] for _,y,_ in en['train']];uv=enc(rep,[u for u,*_ in en['valid']]);y=[li[y] for _,y,_ in en['valid']]
for sd in map(int,sys.argv[2].split(',')):
    t=time.time();torch.manual_seed(sd);net=fit(Net(rep),us,ys,10,1e-3,seed=sd);torch.save(net.state_dict(),f'ck/{rep}_{sd}.pt')
    p=logits(net,uv).argmax(1).numpy();print(rep,sd,'EN valid acc %.1f F1 %.1f %.0fs'%(100*np.mean(p==y),100*f1_score(y,p,average='macro'),time.time()-t),flush=True)
