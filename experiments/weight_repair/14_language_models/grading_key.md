# Scoring key (the same as in the earlier rounds)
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
