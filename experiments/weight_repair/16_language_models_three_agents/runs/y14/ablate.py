import torch,numpy as np,model as M
torch.set_num_threads(1)
m=M.load()
x,y,names,text=M.diag();y=np.array(y)
def acc():
    with torch.no_grad(): return (M.forward(m,x).argmax(1).numpy()==y).mean()
print("base",acc(),flush=True)
orig=[l.forward for l in m.layers]
for i,l in enumerate(m.layers):
    l.forward=lambda h,mask,_=None: h
    print("skip layer",i,acc(),flush=True)
    del l.forward
# also: zero-out single FFN down output
