import json,subprocess
e=json.load(open('e_comp0.json'));big=[i for i in e if i['op']=='tensor'][0];v=big['value']
def t(n,ed):
    json.dump(ed,open('t.json','w'));print(n,subprocess.run(['./tool','apply','t.json'],capture_output=True,text=True).stdout[:160]);subprocess.run(['./tool','rollback'],capture_output=True)
B=dict(op='tensor',name=big['name'],mode='set')
t('ranges',[dict(B,value=v,index=[{"range":[0,64]},{"range":[0,32]},{"range":[0,5]}])])
t('row',[dict(B,value=v[0],index=[0,None,None])])
t('vec',[dict(B,value=v[0][0],index=[0,0,None])])
t('scalar',[dict(B,value=v[0][0][0],index=[0,0,0])])
t('flat',[dict(B,value=sum(sum(v,[]),[]))])
