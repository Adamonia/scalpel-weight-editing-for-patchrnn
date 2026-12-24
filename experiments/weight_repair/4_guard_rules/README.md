# 4. Guard rules
Question: which rule filters wrong edits best? 900 scripted edits (correct, mixed, wrong, noise, shrink, bias) on 15 text models. Plan: `PLAN3.md`. Results: `results3.txt`, `results3b.txt`.

Result. With 200 guard samples the default rule "the metric must not fall" accepts 40.7 % of the harmful edits (most are small). The rule
"the metric must rise" accepts 4.0 %, but it also refuses many useful edits. The p-values of the comparisons are in the result files.
