"""Folders for part C (new models; edits, fine-tuning, both or nothing)."""
import os,shutil,importlib.util,pickle;from blind14 import *;from study7 import *;import blind11 as b11;from cases7 import tab_data
D='/home/claude/runs14/';FB={'P':'t19','B':'t25','C':'t22','D':'t40','E':'t39','F':'t05','G':'t02'}
CARD={'B':b11.CL,'C':b11.SP,'E':b11.WV,'F':b11.TB,'G':b11.GR,'P':'Photo classifier, 1000 ImageNet classes.','D:sub':b11.W+'A word vector is the mean of its subword rows.','D:char':b11.W+'A word vector is the mean of its character n-gram rows.'}
R=lambda s,a,b:(s.replace(a,b),(_ for _ in ()).throw(AssertionError(a)) if a not in s else None)[0]
for r,x in RUN.items():
    if x[0]!='C': continue
    case,sd=CC[x[1]];k=case[0];m,fw,X,y,sp=blind(r);d=D+r;src=f'/home/claude/runs11/{FB[k]}/';shutil.rmtree(d,ignore_errors=True);os.makedirs(d);M=open(src+'model.py').read()
    if k=='P': M=R(M,'mobilenetv2_140',case.split(':')[1])
    if k=='D': old=pickle.load(open(src+'diag.pkl','rb'));import re;M=re.sub(r'nn\.Embedding\(\d+',f'nn.Embedding({m.emb.weight.shape[0]}',M,count=1)
    d0=pickle.load(open(src+'diag.pkl','rb'));pickle.dump({'x':X[:300],'y':y[:300],'class_names':d0['class_names'],'text':d0.get('text')},open(d+'/diag.pkl','wb'));torch.save({a:b.clone() for a,b in m.state_dict().items()},d+'/weights.pt');open(d+'/model.py','w').write(M);open(d+'/README.txt','w').write(CARD.get(case,CARD.get(k))+'\n');shutil.copy(src+'tool',d)
    if k=='F': open(d+'/columns.txt','w').write('\n'.join(f'{i} {h}' for i,h in enumerate(tab_data(sd)[5]))+'\n')
    if k=='G': shutil.copy(src+'graph.npz',d)
    t=open(src+'TASK.md').read().replace('runs11/'+FB[k],'runs14/'+r)
    t=R(t,'If you find a defect, repair it by direct edits of the stored numbers, in any layer.','If you find a defect, improve the model by direct edits of the stored numbers, in any layer, or with the command `finetune` of the tool, or with both.')
    t=R(t,'2. No training: no gradients, no optimizer, no fitting of a new classifier on the labels.','2. No training in your own scripts: no gradients, no optimizer, no fitting of a new classifier on the labels. The command `finetune` of the tool is the only allowed training.')
    t=R(t,'4. A healthy model needs no edit. Commit only an edit that you can justify by a cause that you found, not by a small lucky gain.','4. A healthy model needs no change. Commit only a change that you can justify by a cause that you found, not by a small lucky gain.')
    t=R(t,'what you changed; or that the model is healthy.','what you changed, in which way (edits, fine-tuning or both) and why you chose this way; or that the model is healthy.');open(d+'/TASK.md','w').write(t)
    q=importlib.util.spec_from_file_location('mod_'+r,d+'/model.py');S=importlib.util.module_from_spec(q);q.loader.exec_module(S);a=pred(S.load(),lambda m,x:S.forward(m,x),S.diag()[0]);b=pred(m,fw,X[:300]);print(r,x[1],case,sd,'same answers',bool((a==b).all()),'diag %.1f'%(100*np.mean(a==y[:300])),flush=True);shutil.rmtree(d+'/__pycache__',ignore_errors=True)
