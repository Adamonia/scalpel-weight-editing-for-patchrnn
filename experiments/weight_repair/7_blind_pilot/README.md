# 7. Blind diagnosis, pilot
Question: can a fresh LLM agent (Opus) find and repair a defect that nobody names? One agent for each of 6 models. Plan with amendments: `PLAN6.md`. Results: `results6.txt`, `post6.txt`.

| Model | Original | Agent | Informed repair (p against the agent) |
|---|---|---|---|
| Photos, 6 bits, with ReLU by mistake | 0.8 | 85.5 | 47.2 (p < 0.001) |
| Images, long tail | 75.3 | 83.0 | 85.1 (p < 0.001) |
| Spectrogram, averaged networks | 56.7 | 78.0 | 80.3 (p = 0.19) |
| Text, new classes | 62.0 | 80.2 | 76.2 (p < 0.001) |
| Waveform, new line | 43.7 | 53.1 | 53.1 (p = 1) |
| Healthy | 92.2 | 92.2, no edit | - |

All five gains: p < 0.001 (McNemar, Holm). The photo agent found the ReLU6 mistake of the authors. Its result equals the unrounded original
network with ReLU6 (85.8 %, p = 1). It rewrote almost all weights in closed form, with activations of 300 photos and no labels.
