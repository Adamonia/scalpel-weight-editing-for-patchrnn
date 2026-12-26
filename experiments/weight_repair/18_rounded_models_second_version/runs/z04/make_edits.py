import torch,json,model
m=model.load();x,y,names,_=model.diag()
bns=[(n,mm) for n,mm in m.named_modules() if isinstance(mm,torch.nn.BatchNorm2d)]
for _,b in bns: b.reset_running_stats();b.momentum=None;b.train()
with torch.no_grad():
    for i in range(0,300,50): model.forward(m,x[i:i+50])
m.eval()
edits=[]
for n,b in bns:
    edits.append({"op":"vector","name":n+".running_mean","axis":0,"mode":"set","values":[round(v,6) for v in b.running_mean.tolist()]})
    edits.append({"op":"vector","name":n+".running_var","axis":0,"mode":"set","values":[round(v,6) for v in b.running_var.tolist()]})
json.dump(edits,open("bn_recal.json","w"))
print(len(edits),"edits written")
