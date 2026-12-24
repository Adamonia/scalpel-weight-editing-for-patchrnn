# 5. Fresh agents and a targeted guard
Question 1: do labels help more if only the predictions that the edit changes are labelled? Plan: `PLAN4.md`. Results: `results4.txt`.
Question 2: what do fresh LLM agents propose? Results: `agents.txt`, `agent_effects.txt`.

Result. Targeted labels accept fewer harmful edits than random labels with the "not fall" rule, for the same label cost (p-values in `results4.txt`).
Six valid agent runs made no harmful edit, but all chose the same kind of edit. Run t01 is void because of an error in the harness.
