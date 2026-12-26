import torch,numpy as np,model
m=model.load();x,y,names,_=model.diag();y=np.asarray(y)
def acc():
    with torch.no_grad(): p=torch.cat([model.forward(m,x[i:i+50]).argmax(1) for i in range(0,300,50)]).numpy()
    return (p==y).mean()
print("quantized acc",acc())
model.stored=lambda w,bits=5: w
print("float (unquantized) acc",acc())
for b in [8]:
    model.stored=lambda w,bits=b: model.__dict__['_q'](w,bits)
model.stored=lambda w,bits=8: (lambda lo,hi:(torch.round(w/((hi-lo)/255))*((hi-lo)/255)))(w.min().clamp(max=0),w.max().clamp(min=0))
print("8-bit acc",acc())
