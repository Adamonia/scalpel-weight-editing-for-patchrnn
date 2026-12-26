from a4 import *
m0=ada2(load(),1);b0=m0.fc.bias.clone();m1=pri(m0);d=(m1.fc.bias-b0);d-=d.mean();print('=====\noffset',d.numpy())
json.dump([dict(op='vector',name='fc.bias',axis=0,mode='add',values=[float(t) for t in d])],open('prior.json','w'))
