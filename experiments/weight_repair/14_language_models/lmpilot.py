"""Pilot (not a result): does a real pre-trained language model run here, and does per-tensor rounding damage it?"""
import json,time,sys;sys.argv=sys.argv[:1]
from text import *;import transformers as T,copy
torch.set_num_threads(2);B=torch.load('/home/claude/lm_dl/roberta.pt',weights_only=True);S=B['sd']
c=T.RobertaConfig(vocab_size=50265,max_position_embeddings=514,type_vocab_size=1,pad_token_id=1);m=T.RobertaModel(c,add_pooling_layer=False).eval();N={};P='curated_encoder.'
e=P+'embeddings.inner.'
for a,b in(('word_embeddings.weight',)*2,('token_type_embeddings.weight',)*2,('position_embeddings.weight',)*2,('LayerNorm.weight','layer_norm.weight'),('LayerNorm.bias','layer_norm.bias')): N['embeddings.'+a]=S[e+b]
for i in range(12):
    h=f'encoder.layer.{i}.';s=f'{P}layers.{i}.'
    for w in('weight','bias'):
        for n,t in zip(('query','key','value'),S[s+'mha.input.'+w].chunk(3)): N[h+f'attention.self.{n}.{w}']=t
        for a,b in(('attention.output.dense','mha.output'),('attention.output.LayerNorm','attn_output_layernorm'),('intermediate.dense','ffn.intermediate'),('output.dense','ffn.output'),('output.LayerNorm','ffn_output_layernorm')): N[h+a+'.'+w]=S[s+b+'.'+w]
r=m.load_state_dict(N,strict=False);print('missing',r.missing_keys,'unexpected',r.unexpected_keys)
json.dump(B['bpe']['vocab'],open('/home/claude/lm_dl/vocab.json','w'));open('/home/claude/lm_dl/merges.txt','w').write('#version: 0.2\n'+'\n'.join(' '.join(x) for x in B['bpe']['merges']))
from tokenizers import ByteLevelBPETokenizer;tk=ByteLevelBPETokenizer('/home/claude/lm_dl/vocab.json','/home/claude/lm_dl/merges.txt')
txt=lambda u:u if isinstance(u,str) else ' '.join(u)
@torch.no_grad()
def feat(m,U):
    o=[None]*len(U);I=[[0]+tk.encode(txt(u)).ids[:60]+[2] for u in U];q=sorted(range(len(U)),key=lambda i:len(I[i]))
    for k in range(0,len(q),50):
        j=q[k:k+50];L=max(len(I[i]) for i in j);x=torch.tensor([I[i]+[1]*(L-len(I[i])) for i in j]);h=m(x,attention_mask=(x!=1).long()).last_hidden_state;w=(x!=1)[...,None];h=(h*w).sum(1)/w.sum(1)
        for a,i in enumerate(j): o[i]=h[a]
    return torch.stack(o)
g=random.Random(0);tr=[(u,li[y]) for u,y,_ in en['train']];tr=g.sample(tr,2500);te=D_split()[:900];y=torch.tensor([a for _,a in tr]);yt=torch.tensor([a for _,a in te])
t=time.time();F=feat(m,[u for u,_ in tr]);print('2500 texts %.0fs'%(time.time()-t),repr(txt(te[0][0]))[:80]);mu,sd=F.mean(0),F.std(0)+1e-6;head=nn.Linear(768,len(labs));o=torch.optim.AdamW(head.parameters(),1e-2,weight_decay=1e-2)
for _ in range(200): l=nn.functional.cross_entropy(head((F-mu)/sd),y);o.zero_grad();l.backward();o.step()
acc=lambda m:100*(head((feat(m,[u for u,_ in te])-mu)/sd).argmax(1)==yt).float().mean().item()
print('RoBERTa-base + linear layer, 193 intents, not rounded: %.1f'%acc(m),flush=True)
for bits in(8,6,5,4):
    q=copy.deepcopy(m)
    for n,p in q.named_parameters():
        if p.dim()==2: s=p.abs().max()/(2**(bits-1)-1);p.data=(p/s).round()*s
    print(bits,'bits, one scale per tensor: %.1f'%acc(q),flush=True)
