import sys,os,pickle,textwrap;from study import *
B='/home/claude/tries/'
CARD={'b1':('A:efficientnet_lite0:6',0,'Photo classifier, 1000 ImageNet classes. Weights are stored as 6-bit integers with one scale per weight tensor; model.py reproduces this.'),
'b2':('B',0,'Classifier for 28x28 grey-scale pictures of clothing, 10 classes.'),'b3':('C',0,'Classifier of spoken digits (0-9) from a 32x33 log-mel spectrogram.'),
'b4':('D:sub',0,'Classifier of English voice commands, 193 intents. A word vector is the mean of its subword rows.'),'b5':('E',0,'Classifier of spoken digits (0-9) from the raw waveform (8 kHz).'),'b6':('C',0,'Classifier of spoken digits (0-9) from a 32x33 log-mel spectrogram.')}
def blind(t):
    c,sd,card=CARD[t];m,fw,X,y,sp,_=get(c,sd)
    if t=='b6':
        import cases as K;s=torch.load(Z+'ck/C_0.pt',weights_only=True)[2];m=K.MLP(L=K.C_L);m.load_state_dict(s);m.eval()
    return m,fw,X[:sum(sp)],np.asarray(y[:sum(sp)]),sp,card
if __name__=='__main__':
    q=open(Z+'quant.py').read();cs=open(Z+'cases.py').read();mm=open('/home/claude/exp/e2/model.py').read()
    H='import torch,torch.nn as nn,numpy as np,os,pickle\nF=nn.functional;torch.set_num_threads(1);HERE=os.path.dirname(os.path.abspath(__file__))+"/"\n'
    T='\ndef load():\n    m=make();m.load_state_dict(torch.load(HERE+"weights.pt",weights_only=True));return m.eval()\ndef diag():\n    d=pickle.load(open(HERE+"diag.pkl","rb"));return d["x"],d["y"],d["class_names"],d.get("text")\n'
    cut=lambda s,a,b:s[s.index(a):s.index(b)]
    src={'b1':H+'import timm\n'+'def stored(w,bits=6):\n    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);s=((hi-lo)/(2**bits-1)).clamp(min=1e-12);z=torch.round(-lo/s);return (torch.clamp(torch.round(w/s)+z,0,2**bits-1)-z)*s\nclass Conv(nn.Conv2d):\n    def forward(s,x): return s._conv_forward(x,stored(s.weight),s.bias)\nclass Lin(nn.Linear):\n    def forward(s,x): return F.linear(x,stored(s.weight),s.bias)\n'+'''def make():
    m=timm.create_model("efficientnet_lite0",pretrained=False);mods=list(m.named_modules());par=dict(mods);last=None
    for n,x in mods:            # batch norm is already merged into the convolutions
        if isinstance(x,nn.Conv2d): last=(n,x)
        elif isinstance(x,nn.BatchNorm2d):
            cn,c=last;pn,_,a=cn.rpartition(".");setattr(par[pn] if pn else m,a,Conv(c.in_channels,c.out_channels,c.kernel_size,c.stride,c.padding,c.dilation,c.groups,True))
            act=getattr(x,"act",nn.Identity());pn,_,a=n.rpartition(".");setattr(par[pn] if pn else m,a,nn.Identity() if isinstance(act,nn.Identity) else nn.ReLU())
    l=m.classifier;m.classifier=Lin(l.in_features,l.out_features);return m
def forward(m,x):
    M=torch.tensor([.485,.456,.406]).view(1,3,1,1);S=torch.tensor([.229,.224,.225]).view(1,3,1,1);return m((torch.from_numpy(np.asarray(x)).permute(0,3,1,2).float()/255-M)/S)
''','b2':H+cut(cs,'class Block','def imgs')+'def make(): return ResCNN()\ndef forward(m,x): return m(torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3)\n',
    'b3':H+cut(cs,'class MLP','def pre(')+'def make(): return MLP(L=8)\ndef forward(m,x): return m(torch.from_numpy(np.asarray(x)))\n',
    'b5':H+cut(cs,'class Wave','def wav(')+'def make(): return Wave()\ndef forward(m,x): return m(torch.from_numpy(np.asarray(x))*5)\n'}
    src['b6']=src['b3']
    n4=cut(mm,'class Net','def pack');n4=n4.replace("super().__init__(); s.rep=rep; s.emb=nn.Embedding(nrows(rep),DIM,padding_idx=0)","super().__init__(); s.emb=nn.Embedding(32001,DIM,padding_idx=0)").replace("def __init__(s,rep)","def __init__(s)");i=n4.index("        nn.init.normal_");j=n4.index("        s.dr=");n4=(n4[:i]+n4[j:]).replace("nn.Linear(DIM,len(labs))","nn.Linear(DIM,193)")
    src['b4']=H+'DIM=256\n'+n4+cut(mm,'def pack','def enc(')+'def make(): return Net()\ndef forward(m,x): return m(pack(list(x)))\n'
    for t in CARD:
        m,fw,X,y,sp,card=blind(t);d=B+t;os.makedirs(d,exist_ok=True);torch.save({k:v.clone() for k,v in m.state_dict().items()},d+'/weights.pt');k=t
        names=[str(i) for i in range(10)];txt=None
        if t=='b2': names=['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
        if t=='b1': names=[f[:-5].split('_',1)[1] for f in sorted(os.listdir(Z+'imagenet-sample-images')) if f.endswith('.JPEG')]
        if t=='b4': import text as T_;names=list(T_.labs);txt=[u for u,_ in T_.D_split()[:300]]
        pickle.dump({'x':X[:300],'y':y[:300],'class_names':names,'text':txt},open(d+'/diag.pkl','wb'));open(d+'/model.py','w').write(src[t]+T);open(d+'/README.txt','w').write(card+'\n')
        open(d+'/tool','w').write(open('/home/claude/exp/e4/newtry.sh').read().split("<<'P'\n")[1].split("\nP\n")[0]+'\n');os.chmod(d+'/tool',0o755)
        # the neutral copy must give the same answers
        import importlib.util;sp_=importlib.util.spec_from_file_location('mod_'+t,d+'/model.py');M=importlib.util.module_from_spec(sp_);sp_.loader.exec_module(M);a=pred(M.load(),lambda m,x:M.forward(m,x),M.diag()[0]);b=pred(m,fw,X[:300]);print(t,'same answers:',bool((a==b).all()),'diag acc %.1f'%(100*np.mean(a==y[:300])),flush=True)
