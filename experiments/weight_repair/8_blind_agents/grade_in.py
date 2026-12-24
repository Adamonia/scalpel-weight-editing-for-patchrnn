"""Shuffled diagnoses without the name of the agent model, for the blind grader."""
import json,random;from blind7 import RUN
P=[(r,c) for r,(c,l) in RUN.items()];random.Random(11).shuffle(P);o=[];K={}
for i,(r,c) in enumerate(P): K[f'x{i+1:02d}']=r;o.append(f'### x{i+1:02d} (model {c})\n'+json.load(open(f'/home/claude/zoo/blind7runs/{r}_end.json'))['diagnosis'].strip()+'\n')
import os;os.makedirs('/home/claude/grading',exist_ok=True);open('/home/claude/grading/diagnoses.md','w').write('\n'.join(o));json.dump(K,open('/home/claude/zoo/grade_key.json','w'))
