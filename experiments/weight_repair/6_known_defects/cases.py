import torch,torch.nn as nn,numpy as np,gzip,glob,os,random,sys
torch.set_num_threads(1);Z='/home/claude/zoo/';F=nn.functional
# ---------- B: long-tailed images
def fashion():
    r=lambda f,o:np.frombuffer(gzip.open(Z+'fashion-mnist/data/fashion/'+f).read(),np.uint8,offset=o)
    return r('train-images-idx3-ubyte.gz',16).reshape(-1,28,28),r('train-labels-idx1-ubyte.gz',8).astype(int),r('t10k-images-idx3-ubyte.gz',16).reshape(-1,28,28),r('t10k-labels-idx1-ubyte.gz',8).astype(int)
class Block(nn.Module):
    def __init__(s,a,b,st):
        super().__init__();s.c1=nn.Conv2d(a,b,3,st,1,bias=False);s.b1=nn.BatchNorm2d(b);s.c2=nn.Conv2d(b,b,3,1,1,bias=False);s.b2=nn.BatchNorm2d(b);s.sh=nn.Conv2d(a,b,1,st) if a!=b or st>1 else nn.Identity()
    def forward(s,x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x)))))+s.sh(x))
class ResCNN(nn.Module):
    def __init__(s,k=10): super().__init__();s.body=nn.Sequential(Block(1,16,2),Block(16,32,2),Block(32,64,2));s.fc=nn.Linear(64,k)
    def forward(s,x): return s.fc(s.body(x).mean((2,3)))
def imgs(x): return torch.from_numpy(np.asarray(x)).float().unsqueeze(1)/255-.3
def fit(m,X,y,ep,lr,seed,prep=lambda x:x,bs=64,params=None,train_mode=True):
    torch.manual_seed(seed);g=np.random.default_rng(seed);o=torch.optim.AdamW(params or m.parameters(),lr,weight_decay=5e-4);T=ep*(len(y)//bs+1);sc=torch.optim.lr_scheduler.LambdaLR(o,lambda k:max(.02,1-k/T));y=torch.as_tensor(y)
    for e in range(ep):
        m.train(train_mode);p=g.permutation(len(y))
        for i in range(0,len(p),bs):
            b=p[i:i+bs]
            if len(b)<2: continue
            l=F.cross_entropy(m(prep(X[b])),y[b]);o.zero_grad();l.backward();o.step();sc.step()
    return m.eval()
def data_B(): 
    X,y,Xt,yt=fashion();return X,y,Xt,yt
def train_B(sd):
    X,y,_,_=data_B();g=np.random.default_rng(sd);cl=g.permutation(10);I=[]          # rare classes differ between seeds
    for r,c in enumerate(cl): I.append(g.permutation(np.where(y==c)[0])[:int(5000*(1/200)**(r/9))])
    I=np.concatenate(I);torch.manual_seed(sd);return fit(ResCNN(),X[I],y[I],8,2e-3,sd,imgs),np.bincount(y[I],minlength=10)
# ---------- audio
def audio():
    f=Z+'audio.npz'
    if not os.path.exists(f):
        from scipy.io import wavfile;W=[];y=[];s=[]
        for p in sorted(glob.glob(Z+'free-spoken-digit-dataset/recordings/*.wav')):
            sr,x=wavfile.read(p);x=x.astype(np.float32)/32768;x=x if x.ndim==1 else x[:,0];d,n,_=os.path.basename(p)[:-4].split('_');b=np.zeros(5120,np.float32);x=x[:5120];b[:len(x)]=x;W.append(b);y.append(int(d));s.append(n)
        np.savez(f,W=np.stack(W),y=np.array(y),s=np.array(s))
    a=np.load(f);return a['W'],a['y'],a['s']
def logmel(W,n=256,h=160,M=32):
    x=torch.from_numpy(W);S=torch.stft(x,n,h,window=torch.hann_window(n),return_complex=True).abs()**2;f=torch.linspace(0,4000,n//2+1);mel=lambda q:2595*np.log10(1+q/700);e=700*(10**(np.linspace(mel(60),mel(3900),M+2)/2595)-1);B=torch.zeros(M,n//2+1)
    for i in range(M): B[i]=torch.clamp(torch.minimum((f-e[i])/(e[i+1]-e[i]),(e[i+2]-f)/(e[i+2]-e[i+1])),min=0)
    return (torch.log(B@S+1e-5)/4+1.2).numpy().astype(np.float32)          # (N, 32, 33)
def split_audio(): 
    W,y,s=audio();p=np.random.default_rng(0).permutation(len(y));return W,y,s,p[:1500],p[1500:]
class MLP(nn.Module):
    def __init__(s,d=32*33,w=512,L=5,k=10): super().__init__();s.l=nn.ModuleList([nn.Linear(d if i==0 else w,w) for i in range(L)]+[nn.Linear(w,k)])
    def forward(s,x):
        x=x.flatten(1)
        for l in s.l[:-1]: x=F.relu(l(x))
        return s.l[-1](x)
def pre(m,x):                               # pre-activations of all hidden layers
    o=[];x=x.flatten(1)
    for l in m.l[:-1]: a=l(x);o.append(a);x=F.relu(a)
    return o
C_L,C_K=8,4
@torch.no_grad()
def merge_C(sd,L=None,K=None):                 # average of K independently trained networks after neuron alignment
    from scipy.optimize import linear_sum_assignment as lsa
    L=L or C_L;K=K or C_K;W,y,s,tr,_=split_audio();X=logmel(W);ms=[]
    for k in range(K):
        torch.manual_seed(100*sd+k)
        with torch.enable_grad(): ms.append(fit(MLP(L=L),X[tr],y[tr],25,5e-4,100*sd+k,torch.from_numpy))
    a=ms[0];x=torch.from_numpy(X[tr][:600]);z=lambda t:(t-t.mean(0))/(t.std(0)+1e-6)
    for b in ms[1:]:
        for i in range(L):
            pa,pb=pre(a,x)[i].relu(),pre(b,x)[i].relu();_,q=lsa(-(z(pa).T@z(pb)/len(x)).numpy());b.l[i].weight.data=b.l[i].weight.data[q];b.l[i].bias.data=b.l[i].bias.data[q];b.l[i+1].weight.data=b.l[i+1].weight.data[:,q]
    m=MLP(L=L)
    for i in range(L+1): m.l[i].weight.data=sum(b.l[i].weight.data for b in ms)/K;m.l[i].bias.data=sum(b.l[i].bias.data for b in ms)/K
    return [m.eval()]+ms
# ---------- E: raw waveform
class Wave(nn.Module):
    def __init__(s,k=10):
        super().__init__();L=[];c=1
        for o,ks,st in((32,40,8),(64,5,2),(96,5,2),(128,5,2)): L+=[nn.Conv1d(c,o,ks,st,ks//2),nn.BatchNorm1d(o),nn.ReLU()];c=o
        s.f=nn.Sequential(*L);s.fc=nn.Linear(c,k)
    def forward(s,x): h=s.f(x.unsqueeze(1));return s.fc(h.mean(2)+h.max(2)[0])
def wav(x): return torch.from_numpy(np.asarray(x))*5
def new_mic(W,seed=0):                      # a cheap telephone line: weak level, band limit, hiss
    from scipy.signal import butter,sosfilt;g=np.random.default_rng(seed);s=butter(4,[300,1800],'bandpass',fs=8000,output='sos');x=sosfilt(s,W,axis=1)*.35;return (x+g.normal(0,.004,x.shape)).astype(np.float32)
def train_E(sd):
    W,y,s,tr,_=split_audio();torch.manual_seed(sd);return fit(Wave(),W[tr],y[tr],25,2e-3,sd,wav)
