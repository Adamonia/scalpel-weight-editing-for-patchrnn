# Label-free BN recalibration: split-half validation, then full estimate -> edits.json
import torch,json,time,model as M
t0=time.time();m=M.load();x,y,names,_=M.diag();y=torch.tensor(y)
for q in m.modules():
    if isinstance(q,(M.Conv,M.Lin)): q.weight.data=M.stored(q.weight.data)
M.stored=lambda w:w
g=torch.Generator().manual_seed(0);P=torch.randperm(300,generator=g).numpy()
bn=[(n,q) for n,q in m.named_modules() if isinstance(q,torch.nn.BatchNorm2d)]
old={n:(q.running_mean.clone(),q.running_var.clone()) for n,q in bn}
def run(ids):
    with torch.no_grad(): return torch.cat([M.forward(m,x[ids[i:i+50]]) for i in range(0,len(ids),50)])
def calib(ids):
    for n,q in bn: q.train();q.momentum=None;q.reset_running_stats()
    run(ids);m.eval()
    for n,q in bn:
        dead=old[n][1]<1e-6  # pruned channels: keep stored values
        q.running_mean[dead]=old[n][0][dead];q.running_var[dead]=old[n][1][dead]
        q.running_var.copy_(torch.maximum(q.running_var,.01*old[n][1]))  # floor for nearly silent channels
def rep(tag,ids):
    p=run(ids);t=y[ids];print(tag,"acc",round((p.argmax(1)==t).float().mean().item(),4),"ce",round(torch.nn.functional.cross_entropy(p,t).item(),3),"t",round(time.time()-t0),flush=True);return p
A,B=P[:150],P[150:]
calib(A);rep("calib A test B",B);calib(B);rep("calib B test A",A)
calib(P)
json.dump([{"op":"vector","name":f"{n}.{b}","axis":0,"mode":"set","values":getattr(q,b).tolist()} for n,q in bn for b in("running_mean","running_var")],open(M.HERE+"edits.json","w"))
p=rep("calib all, test all",P);print("pred counts",torch.bincount(p.argmax(1),minlength=100).tolist())
