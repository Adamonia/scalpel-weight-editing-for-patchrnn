"""Downloads the published models, converts them to the neutral form and checks them. Run outside the block, before the sessions."""
import sys,os,json,hashlib,importlib.util,torch,urllib.request;H=os.path.dirname(os.path.abspath(__file__))+'/';sys.path.insert(0,H);from net20 import *;from safetensors.torch import load_file
M=json.load(open(H+'meta.json'))
for k in NAMES:
    d=H+'models/'+k+'/'
    if os.path.exists(d+'weights.pt'): continue
    u='https://huggingface.co/%s/resolve/%s/'%(M[k]['name'],M[k]['revision']);f=H+'dl'
    try: urllib.request.urlretrieve(u+'model.safetensors',f);sd=load_file(f)
    except Exception: urllib.request.urlretrieve(u+'pytorch_model.bin',f);sd=torch.load(f,weights_only=True,map_location='cpu')
    o,n,kind=convert(sd);sha=hashlib.sha256(b''.join(o[z].numpy().tobytes() for z in sorted(o))).hexdigest();assert sha==M[k]['sha'],k+' other weights';torch.save(o,d+'weights.pt')
    s=importlib.util.spec_from_file_location('mod_'+k,d+'model.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);a=m.forward(m.load(),m.diag()[0][:5]);b=torch.tensor(M[k]['check']);assert (a[:,:b.shape[1]]-b).abs().max()<.01,k;print(k,'ok',flush=True);os.remove(f)
print('MODELS OK',flush=True)
