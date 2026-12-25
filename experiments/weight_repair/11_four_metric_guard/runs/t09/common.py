import torch,numpy as np,time,model as M
torch.set_num_threads(1)
QUANT={'on':True,'float':set()}
_st=M.stored
def layers(m): return [(n,x) for n,x in m.named_modules() if isinstance(x,(M.Conv,M.Lin))]
def setfloat(m,names):
    for n,x in layers(m):
        f=n in names
        if isinstance(x,M.Conv): x.forward=(lambda i,s=x:s._conv_forward(i,s.weight,s.bias)) if f else (lambda i,s=x:s._conv_forward(i,_st(s.weight),s.bias))
        else: x.forward=(lambda i,s=x:torch.nn.functional.linear(i,s.weight,s.bias)) if f else (lambda i,s=x:torch.nn.functional.linear(i,_st(s.weight),s.bias))
def run(m,x,bs=10):
    with torch.no_grad(): return torch.cat([M.forward(m,x[i:i+bs]) for i in range(0,len(x),bs)])
def met(lo,y):
    from sklearn.metrics import accuracy_score as a,balanced_accuracy_score as b,f1_score as f,matthews_corrcoef as c
    import warnings;warnings.filterwarnings('ignore')
    p=lo.argmax(1).numpy();return [round(float(v),4) for v in (a(y,p),b(y,p),f(y,p,average='macro'),c(y,p))]
