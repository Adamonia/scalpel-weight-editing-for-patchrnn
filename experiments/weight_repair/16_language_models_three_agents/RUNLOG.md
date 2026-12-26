# Run log of study 16
y05: diagnosis has 130 words (limit 120).
y07: the tool server was stopped by the operating system (out of memory) before any edit. First part of the session: 104402 tokens, 15 calls, 658467 ms. The server is started again (10 guard checks left) and the same agent goes on. From now on the scripts of the agents are stopped before the servers (oom_score_adj of the scripts is raised by meter14.py).
y08 and y09 were interrupted once by a restart of the program that runs the agents; the same agents were continued.
y08, y09: calls and duration are not complete because of the restart (y08: at least 9 calls and 35 minutes after it; y09: 3 calls and 4 minutes after it, about 4 minutes before it).
y11: 142 words; the agent also made a one-minute reminder by mistake and deleted it. y12: 156 words.
y10 was interrupted once by a restart of the program that runs the agents, after about 59 minutes; the same agent was continued.
y16: 143 words; a one-minute reminder was made by mistake and deleted. y10: 5 calls and 10 minutes after the restart.
y17: 140 words.
y22: 135 words; a reminder was made by mistake and deleted.
y23: 122 words.
y26: 136 words.
y27: 128 words, y28: 132 words.
y19: 145 words.
y13: 142 words; a reminder was made by mistake and deleted. y25: the first agent was started before its folder was ready; it saw an empty folder and stopped (63672 tokens). A new agent does the session.
y13: the tool ran out of memory during the final test; it was repeated from the saved state (fin14.py), as in study 14.
y25 was interrupted once by a restart of the program after 26 minutes; the same agent was continued.
y25: 13 calls and 19 minutes after the restart, 26 minutes before it.
y25: the tool ran out of memory during the final test (another program was started too early); it was repeated from the saved state.
Grading: the 15 Opus diagnoses of round 5 are mixed with the 30 new ones and graded again, so that the grader compares all three agents with the same eyes. Decided before the grading.
