from model import *
def load_lean():
    with torch.device("meta"): m=make()
    d=torch.load(HERE+"weights.pt",weights_only=True,mmap=True)
    m.load_state_dict({k:v.float() for k,v in d.items()},assign=True)
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    m.lm.rotary_emb=Qwen2RotaryEmbedding(m.lm.config)
    assert not any(t.is_meta for t in list(m.parameters())+list(m.buffers()))
    return m.eval().requires_grad_(False)
def mem(s):
    import resource; print(s,"peakGB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,flush=True)
