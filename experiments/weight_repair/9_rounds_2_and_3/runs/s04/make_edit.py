import json
edit=[{"op":"tensor","name":"l1.weight","mode":"set","value":0.0,"index":[None,51]}]
json.dump(edit,open('/home/claude/runs8/s04/edit_duration.json','w'))
print(open('/home/claude/runs8/s04/edit_duration.json').read())
