import torch,numpy as np,sys
sys.path.insert(0,'/home/claude/runs8/s33')
import model as M
torch.set_num_threads(1)
m=M.load(); sd=m.state_dict()
E=sd['emb.weight'].numpy()[1:]
mu=E.mean(0); d=np.linalg.norm(E-mu,axis=1)
print("dist to mean pct",np.percentile(d,[0,1,5,50,95,100]).round(3))
print("rows nearest the mean",np.argsort(d)[:5]+1, np.sort(d)[:5].round(3))
cos=(E@mu)/(np.linalg.norm(E,axis=1)*np.linalg.norm(mu)+1e-9)
print("cos to mean pct",np.percentile(cos,[0,1,50,99,100]).round(3))
r=np.round(E,4); _,cnt=np.unique(r,axis=0,return_counts=True); print("dup rows max count",cnt.max())
S=np.linalg.svd(E,compute_uv=False); print("emb sv top",S[:5].round(1),"tail",S[-5:].round(2))
print("sv ratio around 64..",(S[[0,16,32,64,128,200,255]]).round(1))
for nm in ['out.weight','enc.layers.0.linear1.weight','enc.layers.1.linear1.weight','enc.layers.1.linear2.weight']:
    s=np.linalg.svd(sd[nm].numpy(),compute_uv=False); print(nm,s[:4].round(2),s[-4:].round(3))
