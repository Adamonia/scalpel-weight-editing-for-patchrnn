"""Load the RoBERTa-base weights of the official spaCy package into transformers; check that they carry meaning."""
import zipfile,msgpack,io,torch,re,time,transformers as T
torch.set_num_threads(2);z=zipfile.ZipFile('/home/claude/lm_dl/trf.whl');n=[a for a in z.namelist() if a.endswith('transformer/model')][0]
u=lambda b:msgpack.unpackb(b,strict_map_key=False,raw=False);d=u(z.read(n));b=u(d['attrs'][3]['byte_bpe_processor']);s=u(d['shims'][6][0]);st=s['state'];st=torch.load(io.BytesIO(st),weights_only=True) if isinstance(st,bytes) else st
print('bpe',{k:(type(v).__name__,len(v)) for k,v in b.items()});print(len(st));[print(k,tuple(v.shape)) for k,v in list(st.items())[:28]];print(list(st)[-4:])
torch.save({'sd':st,'bpe':b},'/home/claude/lm_dl/roberta.pt')
