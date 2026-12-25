import json
json.dump([{'op':'vector','name':'l1.weight','axis':1,'mode':'scale','values':[0.0 if j==51 else 1.0 for j in range(63)]}],open('e1.json','w'))
