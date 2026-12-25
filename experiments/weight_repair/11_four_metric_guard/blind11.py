"""Neutral workspaces for the blind agents of study 11: one folder per run, r01 ... r30, names carry no information."""
import pickle;from study7 import *;import random
W='Classifier of English voice commands, 193 intents. ';PH='Photo classifier, 1000 ImageNet classes. Weights are stored as 6-bit integers with one scale per weight tensor; model.py reproduces this.'
CL='Classifier for 28x28 grey-scale pictures of clothing, 10 classes.';SP='Classifier of spoken digits (0-9) from a 32x33 log-mel spectrogram.';WV='Classifier of spoken digits (0-9) from the raw waveform (8 kHz).'
TB='Predicts before a phone call if a bank client will buy a term deposit (1 = yes). Input: 63 standardized columns; the names are in columns.txt.';GR='Classifier of medical articles into 3 topics. Input: article numbers; model.py holds the word features and the citation graph (graph.npz).'
C={'d1':('P:mobilenetv2_140:7',0,'Photo classifier, 1000 ImageNet classes.'),'d2':('B',4,CL),'d3':('C',0,SP),'d4':('D:word',2,W+'One vector for each word.'),'d5':('E',2,WV),'d6':('F',4,TB),'d7':('G',4,GR),'h1':('E',3,WV),'h2':('F',2,TB),'h3':('G',2,GR)}
LLM=['haiku','sonnet','opus','fable'];RUN=[(c,l) for c in C for l in LLM];random.Random(4).shuffle(RUN);RUN={f't{i+1:02d}':x for i,x in enumerate(RUN)}
def blind(c):
    case,sd,card=C[c]
    if c[0]=='h': m,fw,X,y,sp=healthy(case,sd)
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
    tool=open('/home/claude/tries/b1/tool').read();D='/home/claude/runs11';os.makedirs(D,exist_ok=True)
    TK=open('/home/claude/runs8/s27/TASK.md').read().replace('runs8/s27','RUNS/ID')
    TK=TK.replace('of which you see only the accuracy, and','of which you see only four metrics (accuracy, balanced accuracy, macro F1, MCC), and')
    TK=TK.replace('Do not use the web and do not start other agents.','Do not use the web, memory files or past chats, and do not start other agents.')
    TK=TK.replace('Answer only with the word done; the diagnosis is read from the file.','Answer only with the word done and the exact model ID that your environment section states; the diagnosis is read from the file.')
    for r,(c,l) in RUN.items():
        case,sd,_=C[c];m,fw,X,y,sp,card=blind(c);d=f'{D}/{r}';shutil.rmtree(d,ignore_errors=True);os.makedirs(d);k=case[0];src=old[k]
        if k=='D': src=src.replace('ROWS',str(m.emb.weight.shape[0]))
        if k=='P': src=src.replace('efficientnet_lite0',case.split(':')[1]).replace('bits=6','bits='+case.split(':')[2])
        torch.save({a:b.clone() for a,b in m.state_dict().items()},d+'/weights.pt');names=[str(i) for i in range(10)];txt=None
        if k=='B': names=['T-shirt','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
        if k=='P': names=[f[:-5].split('_',1)[1] for f in sorted(os.listdir(Z+'imagenet-sample-images')) if f.endswith('.JPEG')]
        if k=='D': import text as T_;names=list(T_.labs);txt=[u for u,_ in T_.D_split()[:300]]
        if k=='F': names=['no','yes'];open(d+'/columns.txt','w').write('\n'.join(f'{i} {h}' for i,h in enumerate(tab_data(sd)[5]))+'\n')
        if k=='G': names=['0','1','2'];g=graph();np.savez(d+'/graph.npz',features=g['x'].numpy(),edges=g['e'].numpy())
        pickle.dump({'x':X[:300],'y':y[:300],'class_names':names,'text':txt},open(d+'/diag.pkl','wb'));open(d+'/model.py','w').write(src);open(d+'/README.txt','w').write(card+'\n');open(d+'/tool','w').write(tool);open(d+'/TASK.md','w').write(TK.replace('RUNS/ID','runs11/'+r));os.chmod(d+'/tool',0o755)
        if l=='haiku':
            sp_=importlib.util.spec_from_file_location('mod_'+c,d+'/model.py');M=importlib.util.module_from_spec(sp_);sp_.loader.exec_module(M);a=pred(M.load(),lambda m,x:M.forward(m,x),M.diag()[0]);b=pred(m,fw,X[:300]);print(c,'same answers:',bool((a==b).all()),'diag %.1f'%(100*np.mean(a==y[:300])),flush=True)
            shutil.rmtree(d+'/__pycache__',ignore_errors=True)
