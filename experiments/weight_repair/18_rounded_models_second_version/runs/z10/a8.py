import json
e=json.load(open('edit_bn.json'))
json.dump([q for q in e if q['name'].endswith('mean')],open('edit_mean.json','w'))
