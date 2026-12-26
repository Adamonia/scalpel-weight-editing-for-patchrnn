from model import *
m=load();X,y,names,txt=diag();y=torch.tensor(y)
H=[];h=m.out.register_forward_pre_hook(lambda mod,i:H.append(i[0]))
L=forward(m,X)
q=sorted(range(len(X)),key=lambda i:len(X[i]));F_=torch.zeros(len(X),768);F_[q]=torch.cat(H)
W=m.out.weight;Fc=F_-F_.mean(0)
cs=[];
for c in y.unique():
    mu=Fc[y==c].mean(0);s=F.cosine_similarity(W-W.mean(0),mu[None]);r=int((s>s[c]).sum());cs.append((r,int((y==c).sum()),names[c],names[int(s.argmax())],float(s[c])))
print()
for n in ["Wikipedia.RandomPage","Weather.WeatherTomorrowInLocation","Wikipedia.ScrollDown"]:
    c=names.index(n);ix=(y==c).nonzero().flatten()
    print(n,"bias %.3f norm %.3f"%(m.out.bias[c],W[c].norm()),[(names[int(L[i].argmax())],int((L[i]>L[i,c]).sum()),round(float(L[i].max()-L[i,c]),1)) for i in ix])
