exec(open('e.py').read().split('with torch.no_grad():\n    A=')[0])
import collections
def run():
    with torch.no_grad(): return m(X)
def rep(tag):
    p=run().argmax(1); 
    print(tag,"acc",(p==y).float().mean().item(),{c_:(int((y==c_).sum()),int((p==c_).sum()),int(((p==c_)&(y==c_)).sum())) for c_ in (137,138,160,161,116,140,166)})
rep("base")
o=W2.clone(); L.linear2.weight.data.zero_(); rep("noffn1"); L.linear2.weight.data.copy_(o)
# head ablations
for li in (0,1):
    op=m.enc.layers[li].self_attn.out_proj.weight.data
    for hd in range(4):
        s=op[:,hd*64:(hd+1)*64].clone(); op[:,hd*64:(hd+1)*64]=0
        with torch.no_grad(): o_=run()
        print("L",li,"head",hd,round((o_.argmax(1)==y).float().mean().item(),4),round(F.cross_entropy(o_,y).item(),4)); op[:,hd*64:(hd+1)*64]=s
