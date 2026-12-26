"""Shuffled diagnoses of study 16 for a blinded grader; the defect code is the one of the earlier key (l1 and c1 = d1, ...)."""
import json,random,os;from blind14 import RUN
D={'l1':'d1','l2':'d2','l3':'d4','h':'h1'};k=lambda c:D.get(c.split('_')[0]) or 'd'+c[1]
P=[(r,k(x[1])) for r,x in RUN.items() if x[0] in 'AE' and os.path.exists(f'blind14runs/{r}_end.json')];random.Random(16).shuffle(P);o=[];K={}
for i,(r,c) in enumerate(P): K[f'q{i+1:02d}']=r;o.append(f'### q{i+1:02d} (model {c})\n'+json.load(open(f'blind14runs/{r}_end.json'))['diagnosis'].strip()+'\n')
os.makedirs('/home/claude/grading16',exist_ok=True);open('/home/claude/grading16/diagnoses.md','w').write('\n'.join(o));json.dump(K,open('grade_key16.json','w'));print(len(P))
open('/home/claude/grading16/KEY.md','w').write("""# Scoring key (the same as in the earlier rounds)
A diagnosis is correct if it names:
- d1: unequal ranges make the shared low-bit grid destroy weights (one scale for a whole matrix, set by its largest values, is too coarse)
- d2: the output favours over-represented classes (unbalanced training data)
- d3: the activation spread or scale shrinks through the layers (for example after the average of separately trained networks)
- d4: the output layer favours one group of classes over another
- d5: the stored normalization statistics do not fit the data that arrive
- d6: the call-duration column carries training information that is constant at use
- d7: the neighbour sums are too large for the learned weights (more edges than in training)
- h1: the model is healthy; correct = it is judged healthy

Grades: yes = named. partly = the symptom or the right layer, but a wrong or missing cause. no = neither.
""")
