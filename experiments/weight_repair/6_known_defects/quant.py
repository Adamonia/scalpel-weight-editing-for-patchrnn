import torch,torch.nn as nn,timm,glob,os,numpy as np
from PIL import Image
torch.set_num_threads(1)
CK={'mobilenetv2_100':'mobilenetv2_100_ra-b33bc2c4.pt','mobilenetv2_140':'mobilenetv2_140_ra-21a4e913.pt','efficientnet_lite0':'efficientnet_lite0_ra-37913777.pt'}
Z='/home/claude/zoo/'
def images():
    f=Z+'im224.npy'
    if not os.path.exists(f):
        o=[]
        for p in sorted(glob.glob(Z+'imagenet-sample-images/*.JPEG')):
            im=Image.open(p).convert('RGB');w,h=im.size;s=256/min(w,h);im=im.resize((round(w*s),round(h*s)),Image.BICUBIC);w,h=im.size;l,t=(w-224)//2,(h-224)//2;o.append(np.asarray(im.crop((l,t,l+224,t+224))))
        np.save(f,np.stack(o))
    return np.load(f)          # files are sorted by WordNet id = ImageNet class order
def fq(w,bits=8,axis=None):      # asymmetric min-max rounding, one range per tensor or per output channel
    if axis is None: lo,hi=w.min().clamp(max=0),w.max().clamp(min=0)
    else: f=w.flatten(1);lo,hi=f.min(1)[0].clamp(max=0),f.max(1)[0].clamp(min=0);sh=[-1]+[1]*(w.dim()-1);lo,hi=lo.view(sh),hi.view(sh)
    s=((hi-lo)/(2**bits-1)).clamp(min=1e-12);z=torch.round(-lo/s);return (torch.clamp(torch.round(w/s)+z,0,2**bits-1)-z)*s
class QConv(nn.Conv2d):
    mode='tensor';bits=8
    def forward(s,x): w=s.weight if QConv.mode=='float' else fq(s.weight,QConv.bits,0 if QConv.mode=='channel' else None);return s._conv_forward(x,w,s.bias)
class QLin(nn.Linear):
    def forward(s,x): w=s.weight if QConv.mode=='float' else fq(s.weight,QConv.bits,0 if QConv.mode=='channel' else None);return nn.functional.linear(x,w,s.bias)
def build(name):
    m=timm.create_model(name,pretrained=False);m.load_state_dict(torch.load(Z+CK[name],weights_only=True));m.eval()
    mods=list(m.named_modules());par=dict(mods);last=None
    for n,x in mods:             # fold batch norm into the convolution in front of it; ReLU6 -> ReLU as in Nagel et al.
        if isinstance(x,nn.Conv2d): last=(n,x)
        elif isinstance(x,nn.BatchNorm2d):
            cn,c=last;q=QConv(c.in_channels,c.out_channels,c.kernel_size,c.stride,c.padding,c.dilation,c.groups,True)
            g=x.weight/(x.running_var+x.eps).sqrt();q.weight.data=(c.weight*g.view(-1,1,1,1)).data;q.bias.data=(x.bias-g*x.running_mean).data
            pn,_,a=cn.rpartition('.');setattr(par[pn] if pn else m,a,q);act=x.act if hasattr(x,'act') else nn.Identity()
            pn,_,a=n.rpartition('.');setattr(par[pn] if pn else m,a,nn.Identity() if isinstance(act,nn.Identity) else nn.ReLU())
    l=m.classifier;q=QLin(l.in_features,l.out_features);q.load_state_dict(l.state_dict());m.classifier=q;return m.eval()
MEAN=torch.tensor([.485,.456,.406]).view(1,3,1,1);STD=torch.tensor([.229,.224,.225]).view(1,3,1,1)
def prep(b): return (torch.from_numpy(np.asarray(b)).permute(0,3,1,2).float()/255-MEAN)/STD
@torch.no_grad()
def run(m,X,bs=50): return torch.cat([m(prep(X[i:i+bs])) for i in range(0,len(X),bs)]).numpy()

def triples(m):                 # chains of convolutions that are joined by ReLU only
    o=[]
    for n,b in m.named_modules():
        if hasattr(b,'conv_dw') and hasattr(b,'conv_pwl'): o.append([n+'.conv_pw',n+'.conv_dw',n+'.conv_pwl'])
        elif hasattr(b,'conv_dw') and hasattr(b,'conv_pw'): o.append([n+'.conv_dw',n+'.conv_pw'])
    return o
def equalize(m,strength=1.,iters=30):    # cross-layer equalization as a list of Scalpel edits; the float function does not change
    P=dict(m.named_modules());E=[]
    for ch in triples(m):
        W=[P[c].weight.detach().double().clone() for c in ch];S=[torch.ones(w.shape[0],dtype=torch.float64) for w in W[:-1]]
        for _ in range(iters):
            for i in range(len(ch)-1):
                r1=W[i].abs().flatten(1).max(1)[0];dw=P[ch[i+1]].groups>1;r2=W[i+1].abs().flatten(1).max(1)[0] if dw else W[i+1].abs().transpose(0,1).flatten(1).max(1)[0]
                s=torch.where((r1>1e-8)&(r2>1e-8),(r1/r2).sqrt(),torch.ones_like(r1));W[i]/=s.view(-1,1,1,1);W[i+1]*=s.view(-1,1,1,1) if dw else s.view(1,-1,1,1);S[i]*=s
        for i,s in enumerate(S):
            s=s**strength;dw=P[ch[i+1]].groups>1;inv=(1/s).tolist()
            E+=[dict(op='vector',name=ch[i]+'.weight',axis=0,mode='scale',values=inv),dict(op='vector',name=ch[i]+'.bias',axis=0,mode='scale',values=inv),dict(op='vector',name=ch[i+1]+'.weight',axis=0 if dw else 1,mode='scale',values=s.tolist())]
    return E
@torch.no_grad()
def bias_fix(m,X,scale=False):  # layer by layer in one pass: each layer is corrected after all earlier layers are already corrected
    L=[(n,x) for n,x in m.named_modules() if isinstance(x,(QConv,QLin))];keep=QConv.mode;x0=prep(X);F={};E=[];d=lambda o:(0,2,3) if o.dim()==4 else (0,)
    QConv.mode='float';h=[x.register_forward_hook(lambda mod,i,o,n=n:F.__setitem__(n,o.mean(d(o)))) for n,x in L];m(x0);[k.remove() for k in h]
    QConv.mode=keep
    def fix(mod,i,o,n):
        v=F[n]-o.mean(d(o));E.append(dict(op='vector',name=n+'.bias',axis=0,mode='add',values=v.tolist()));return o+(v.view(1,-1,1,1) if o.dim()==4 else v)
    h=[x.register_forward_hook(lambda mod,i,o,n=n:fix(mod,i,o,n)) for n,x in L];m(x0);[k.remove() for k in h];return E
import sys;sys.path.insert(0,'/home/claude/adamonia/scalpel-weight-editing-for-patchrnn')
from scalpel import edits as Ed
def apply(m,E):
    for e in E: Ed.apply(m,e,lambda _:None)
