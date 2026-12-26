import torch,torch.nn as nn,numpy as np,os,pickle,json
F=nn.functional;torch.set_num_threads(1);HERE=os.path.dirname(os.path.abspath(__file__))+"/"
BITS=0;STEM,HEAD,BLOCKS=0,0,[]
def stored(w,bits=BITS):
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);s=((hi-lo)/(2**bits-1)).clamp(min=1e-12);z=torch.round(-lo/s);return (torch.clamp(torch.round(w/s)+z,0,2**bits-1)-z)*s
class Conv(nn.Conv2d):
    def forward(s,x): return s._conv_forward(x,stored(s.weight),None)
class Lin(nn.Linear):
    def forward(s,x): return F.linear(x,stored(s.weight),s.bias)
def conv(i,o,k=1,st=1,g=1): return Conv(i,o,k,st,k//2,groups=g,bias=False)
class First(nn.Module):
    def __init__(s,i,mid,o,k,st,skip): super().__init__();s.conv_dw=conv(i,i,k,st,i);s.bn1=nn.BatchNorm2d(i);s.conv_pw=conv(i,o);s.bn2=nn.BatchNorm2d(o)
    def forward(s,x): return s.bn2(s.conv_pw(F.relu6(s.bn1(s.conv_dw(x)))))
class Block(nn.Module):
    def __init__(s,i,mid,o,k,st,skip): super().__init__();s.skip=skip;s.conv_pw=conv(i,mid);s.bn1=nn.BatchNorm2d(mid);s.conv_dw=conv(mid,mid,k,st,mid);s.bn2=nn.BatchNorm2d(mid);s.conv_pwl=conv(mid,o);s.bn3=nn.BatchNorm2d(o)
    def forward(s,x): h=F.relu6(s.bn1(s.conv_pw(x)));h=F.relu6(s.bn2(s.conv_dw(h)));h=s.bn3(s.conv_pwl(h));return x+h if s.skip else h
class Net(nn.Module):
    def __init__(s,classes=100):
        super().__init__();s.conv_stem=conv(3,STEM,3,2);s.bn1=nn.BatchNorm2d(STEM);i=STEM;B=[]
        for a,g in enumerate(BLOCKS):
            q=[]
            for mid,o,k,st,skip in g: q.append((Block if a else First)(i,mid,o,k,st,skip));i=o
            B.append(nn.Sequential(*q))
        s.blocks=nn.Sequential(*B);s.conv_head=conv(i,HEAD);s.bn2=nn.BatchNorm2d(HEAD);s.classifier=Lin(HEAD,classes)
    def forward(s,x): return s.classifier(F.relu6(s.bn2(s.conv_head(s.blocks(F.relu6(s.bn1(s.conv_stem(x))))))).mean((2,3)))
def forward(m,x):
    M=torch.tensor([.485,.456,.406]).view(1,3,1,1);S=torch.tensor([.229,.224,.225]).view(1,3,1,1);d=next(m.parameters()).device;return m(((torch.from_numpy(np.asarray(x)).permute(0,3,1,2).float()/255-M)/S).to(d))
def load():
    m=Net();m.load_state_dict(torch.load(HERE+"weights.pt",weights_only=True));return m.eval()
def diag():
    d=pickle.load(open(HERE+"diag.pkl","rb"));return d["x"],d["y"],d["class_names"],d.get("text")
