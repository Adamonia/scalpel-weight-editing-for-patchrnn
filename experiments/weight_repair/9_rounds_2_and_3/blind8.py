"""Neutral workspaces for the blind agents of study 7: one folder per run, r01 ... r30, names carry no information."""
import pickle;from study7 import *;import random
W='Classifier of English voice commands, 193 intents. ';PH='Photo classifier, 1000 ImageNet classes. Weights are stored as 6-bit integers with one scale per weight tensor; model.py reproduces this.'
CL='Classifier for 28x28 grey-scale pictures of clothing, 10 classes.';SP='Classifier of spoken digits (0-9) from a 32x33 log-mel spectrogram.';WV='Classifier of spoken digits (0-9) from the raw waveform (8 kHz).'
TB='Predicts before a phone call if a bank client will buy a term deposit (1 = yes). Input: 63 standardized columns; the names are in columns.txt.';GR='Classifier of medical articles into 3 topics. Input: article numbers; model.py holds the word features and the citation graph (graph.npz).'
C={'2d1':('P:efficientnet_lite0:6',0,PH),'2d2':('B',2,CL),'2d3':('C',2,SP),'2d4':('D:sub',1,W+'A word vector is the mean of its subword rows.'),'2d5':('E',3,WV),'2d6':('F',2,TB),'2d7':('G',2,GR),'2h1':('E',0,WV),'2h2':('F',0,TB),'2h3':('G',0,GR),
'3d1':('P:mobilenetv2_140:6',0,PH),'3d2':('B',3,CL),'3d3':('C',3,SP),'3d4':('D:char',1,W+'A word vector is the mean of its character n-gram rows.'),'3d5':('E',4,WV),'3d6':('F',3,TB),'3d7':('G',3,GR),'3h1':('E',1,WV),'3h2':('F',4,TB),'3h3':('G',4,GR)}
LLM=['haiku','sonnet','opus'];RUN={}
for q in '23':
    x=[(c,l) for c in C if c[0]==q for l in LLM];random.Random(int(q)).shuffle(x)
    for z in x: RUN[f's{len(RUN)+1:02d}']=z
def blind(c):
    case,sd,card=C[c]
    if c[1]=='h': m,fw,X,y,sp=healthy(case,sd)
    else: m,fw,X,y,sp,_=get(case,sd)
    n=sum(sp);return m,fw,X[:n],np.asarray(y[:n]),sp,card
if __name__=='__main__':
    import os,shutil,importlib.util;from cases7 import tab_data,pubmed
    old={k:open(f'/home/claude/tries/{b}/model.py').read() for k,b in(('B','b2'),('C','b3'),('E','b5'),('D','b4'),('P','b1'))};old['D']=old['D'].replace('nn.Embedding(32001','nn.Embedding(ROWS');c7=open(Z+'cases7.py').read()
    H='import torch,torch.nn as nn,numpy as np,os,pickle\nF=nn.functional;torch.set_num_threads(1);HERE=os.path.dirname(os.path.abspath(__file__))+"/"\n';T=old['B'][old['B'].index('\ndef load():'):]
    cut=lambda a,b:c7[c7.index(a):c7.index(b)].replace('F_.','F.')
    old['F']=H+cut('class Tab','def bank')+'def make(): return Tab()\ndef forward(m,x): return m(torch.from_numpy(np.asarray(x)))\n'+T
    old['G']=H+cut('class GNN','both=lambda')+'def make(): return GNN(L=3)\n_g=np.load(HERE+"graph.npz");FEATURES=torch.from_numpy(_g["features"]);EDGES=torch.from_numpy(_g["edges"])   # EDGES: 2 x n, both directions\ndef forward(m,x): return m(FEATURES,EDGES)[np.asarray(x)]\n'+T
    old['P']=old['P'].replace('nn.ReLU())','nn.ReLU6())')
    tool=open('/home/claude/tries/b1/tool').read();D='/home/claude/runs8';os.makedirs(D,exist_ok=True)
    TK=open('/home/claude/runs7/r01/TASK.md').read().replace('Answer with the text of diagnosis.txt only.','Answer only with the word done; the diagnosis is read from the file.')
    for r,(c,l) in RUN.items():
        case,sd,_=C[c];m,fw,X,y,sp,card=blind(c);d=f'{D}/{r}';shutil.rmtree(d,ignore_errors=True);os.makedirs(d);k=case[0];src=old[k]
        if k=='D': src=src.replace('ROWS',str(m.emb.weight.shape[0]))
        if k=='P': src=src.replace('efficientnet_lite0',case.split(':')[1])
        torch.save({a:b.clone() for a,b in m.state_dict().items()},d+'/weights.pt');names=[str(i) for i in range(10)];txt=None
        if k=='B': names=['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
        if k=='P': names=[f[:-5].split('_',1)[1] for f in sorted(os.listdir(Z+'imagenet-sample-images')) if f.endswith('.JPEG')]
        if k=='D': import text as T_;names=list(T_.labs);txt=[u for u,_ in T_.D_split()[:300]]
        if k=='F': names=['no','yes'];open(d+'/columns.txt','w').write('\n'.join(f'{i} {h}' for i,h in enumerate(tab_data(sd)[5]))+'\n')
        if k=='G': names=['0','1','2'];g=graph();np.savez(d+'/graph.npz',features=g['x'].numpy(),edges=g['e'].numpy())
        pickle.dump({'x':X[:300],'y':y[:300],'class_names':names,'text':txt},open(d+'/diag.pkl','wb'));open(d+'/model.py','w').write(src);open(d+'/README.txt','w').write(card+'\n');open(d+'/tool','w').write(tool);open(d+'/TASK.md','w').write(TK.replace('runs7/r01','runs8/'+r));os.chmod(d+'/tool',0o755)
        if l=='haiku':
            sp_=importlib.util.spec_from_file_location('mod_'+c,d+'/model.py');M=importlib.util.module_from_spec(sp_);sp_.loader.exec_module(M);a=pred(M.load(),lambda m,x:M.forward(m,x),M.diag()[0]);b=pred(m,fw,X[:300]);print(c,'same answers:',bool((a==b).all()),'diag %.1f'%(100*np.mean(a==y[:300])),flush=True)
            shutil.rmtree(d+'/__pycache__',ignore_errors=True)
