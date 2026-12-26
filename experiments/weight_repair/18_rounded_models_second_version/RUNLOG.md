# Run log of study 18 (all times 2026-12-26, local time of the computer)
- Context check of Claude Code on the author's computer: Haiku 5.5 and Opus 5.6 saw no memory, no project notes, no earlier messages. They saw an e-mail address and the name of the working folder.
- Two mechanical tests on block 9 (k01, k02, Haiku). They are not part of the results.
- 20:31 to 21:28: 19 sessions, three at the same time, each a new process. All ended with a diagnosis. No session was stopped by the provider, repeated, or continued.
- Shell commands other than Python and simple file commands were refused by the permission list (0 to 7 for each session). The agents then used another way.
- Audit of all recorded commands: no agent opened data outside its folder. Some paths point to the temporary folder in which Claude Code keeps the output of the agent's own commands.
- The guard labels were read by the runner into memory, and the file was deleted before the first session. The holdout samples were never on that computer.
- The committed edits were applied again on another computer. Guard accuracy was the same for all 16 edited models. Then the holdout part was read once.
- The fine-tuning baseline and the scaling options of the toolbox ran on the graphics card of the same computer. One model differs by 0.3 points in guard accuracy between the two computers (p5, 75.0 and 74.7).
- Amendment 1 of the plan was written before the holdout part was read.
