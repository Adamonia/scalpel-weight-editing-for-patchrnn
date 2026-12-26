"""Study 18: photograph models whose weights exist only in rounded form. Data: ImageNetV2 (matched frequency), 10 photographs for each class.
The 1000 classes are divided at random (seed 18) into 10 blocks of 100. Each model gets its own block and is a classifier of these 100 classes (the matching rows of the public output layer).
For each class 3 photographs are diagnostic, 3 are guard and 4 are holdout samples. Block 9 is used only for the pilot."""
import sys,os,glob,json,numpy as np,torch,torch.nn as nn,timm;from PIL import Image
Z='/home/claude/zoo/';V=Z+'v2/x/imagenetv2-matched-frequency-format-val/';CK={'mobilenetv2_100':'mobilenetv2_100_ra-b33bc2c4.pt','mobilenetv2_140':'mobilenetv2_140_ra-21a4e913.pt','efficientnet_lite0':'efficientnet_lite0_ra-37913777.pt'}
BLOCK=np.random.default_rng(18).permutation(1000).reshape(10,100)
# name: architecture, bits, block. p1-p3 replace D1 of rounds 1-3 (and 6), p4 of round 4 (and part B of round 5), p5 and p6 of part C of round 5
CASE={'p1':('mobilenetv2_100',5,0),'p2':('efficientnet_lite0',5,1),'p3':('mobilenetv2_140',5,2),'p4':('mobilenetv2_140',6,3),'p5':('mobilenetv2_100',6,4),'p6':('efficientnet_lite0',5,5),'t1':('mobilenetv2_100',5,9),'t2':('efficientnet_lite0',5,9),'t3':('mobilenetv2_140',5,9),'t4':('mobilenetv2_140',6,9),'t5':('mobilenetv2_100',6,9),'t6':('efficientnet_lite0',6,9)}
def names():
    f=sorted(q for q in os.listdir(Z+'imagenet-sample-images') if q.endswith('.JPEG'));assert len(f)==1000;return [q[:-5].split('_',1)[1] for q in f]
def load(p):
    im=Image.open(p).convert('RGB');w,h=im.size;s=256/min(w,h);im=im.resize((round(w*s),round(h*s)),Image.BICUBIC);w,h=im.size;l,t=(w-224)//2,(h-224)//2;return np.asarray(im.crop((l,t,l+224,t+224)))
def data(b):
    f=Z+f'v2/block{b}.npz'
    if not os.path.exists(f):
        g=np.random.default_rng(1800+b);P=[[],[],[]]
        for k,c in enumerate(BLOCK[b]):
            q=sorted(glob.glob(V+f'{c}/*.jpeg'));assert len(q)==10;q=[q[i] for i in g.permutation(10)]
            for part,sl in zip(P,(q[:3],q[3:6],q[6:])): part+=[(x,k) for x in sl]
        L=[part[i] for part in P for i in g.permutation(len(part))];np.savez(f,x=np.stack([load(p) for p,_ in L]),y=np.array([k for _,k in L]),src=np.array([p[len(V):] for p,_ in L]))
    d=np.load(f);return d['x'],d['y']
def fq(w,bits):
    lo,hi=w.min().clamp(max=0),w.max().clamp(min=0);s=((hi-lo)/(2**bits-1)).clamp(min=1e-12);z=torch.round(-lo/s);return (torch.clamp(torch.round(w/s)+z,0,2**bits-1)-z)*s
class Conv(nn.Conv2d):
    bits=5;ste=False
    def forward(s,x):
        q=fq(s.weight,s.bits)
        if Conv.ste: q=s.weight+(q-s.weight).detach()
        return s._conv_forward(x,q,s.bias)
class Lin(nn.Linear):
    bits=5
    def forward(s,x):
        q=fq(s.weight,s.bits)
        if Conv.ste: q=s.weight+(q-s.weight).detach()
        return nn.functional.linear(x,q,s.bias)
def original(a,b):                 # public weights, 100 output rows, not rounded
    m=timm.create_model(a,pretrained=False);m.load_state_dict(torch.load(Z+CK[a],weights_only=True));l=m.classifier;c=nn.Linear(l.in_features,100);c.weight.data=l.weight.data[BLOCK[b]].clone();c.bias.data=l.bias.data[BLOCK[b]].clone();m.classifier=c;return m.eval().requires_grad_(False)
def rounded(m,bits,store=True):    # the stored numbers are the rounded ones; the model rounds again when it runs, which changes nothing
    for x in m.modules():
        if type(x) in(nn.Conv2d,nn.Linear):
            x.__class__=Conv if type(x) is nn.Conv2d else Lin;x.bits=bits
            if store: x.weight.data=fq(x.weight.data,bits)
    return m
MEAN=torch.tensor([.485,.456,.406]).view(1,3,1,1);STD=torch.tensor([.229,.224,.225]).view(1,3,1,1)
def prep(b): return (torch.from_numpy(np.asarray(b)).permute(0,3,1,2).float()/255-MEAN)/STD
fw=lambda m,x:m(prep(x))
@torch.no_grad()
def logits(m,X,bs=50): return np.concatenate([fw(m,X[i:i+bs]).numpy() for i in range(0,len(X),bs)]).astype(np.float64)
def case(c): a,bits,b=CASE[c];X,y=data(b);return rounded(original(a,b),bits),X,y
@torch.no_grad()
def restat(m,X,bs=300):            # the means and variances of batch norm are measured again, no labels
    B=[x for x in m.modules() if isinstance(x,nn.BatchNorm2d)]
    for x in B: x.reset_running_stats();x.momentum=None
    m.train();[fw(m,X[i:i+50]) for i in range(0,len(X),50)];return m.eval()
if __name__=='__main__':
    torch.set_num_threads(2);from main7 import calib;import copy
    for c in sys.argv[1:]:
        a,bits,b=CASE[c];X,y=data(b);A=lambda L:100*np.mean(L[300:600].argmax(1)==y[300:600]);X=X[:600];o=logits(original(a,b),X);m,_,_=case(c);L=logits(m,X);r=logits(restat(copy.deepcopy(m),X[:300]),X)
        print(c,a,bits,'bits | guard: not rounded %.1f | rounded %.1f | output bias %.1f | statistics again %.1f | both %.1f'%(A(o),A(L),A(L+calib(L[:300],y[:300])),A(r),A(r+calib(r[:300],y[:300]))),flush=True)
