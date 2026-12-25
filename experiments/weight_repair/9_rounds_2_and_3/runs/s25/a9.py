src=open('a8.py').read().split("bases=")[0];exec(src)
HH=[];h=m.out.register_forward_hook(lambda a,i,o:HH.append(i[0]) and None)
with torch.no_grad(): model.forward(m,x)
H=HH[0];W=m.out.weight.data;b=m.out.bias.data
def edit(H,L,y,g,eta,n0):
  mu=H.mean(0);W2=W-W.mean(0)
  top=L.topk(3,0)[0].mean(0);s=(9.5/top.clamp(3,9.5))**g;W2=W2*s[:,None]
  b2=b+(L-H@W.T-b).mean(0)*0+ (W-W2)@mu   # keep each class's mean logit when row is rescaled
  if eta:
    P=F.softmax(L,1);n=torch.bincount(y,minlength=C).float()
    O=F.one_hot(y,C).float();D=(O-P).T@(H-mu)      # residual class-mean direction (closed form)
    D=D/(n+n0)[:,None]/ (H-mu).pow(2).sum(1).mean();W2=W2+eta*D;
  return W2,b2
for g in(0,.5,1):
 for eta,n0 in((0,0),(2,3),(5,3),(10,3)):
  r=[]
  for a,q in sp:
    W2,b2=edit(H[a],L[a],y[a],g,eta,n0);La=H[a]@W2.T+b2;d=match(La,y[a],10,base(La,'top',1.));r.append(a_(H[q]@W2.T+b2,y[q],d))
  print(g,eta,n0,round(np.mean(r),3),flush=True)
