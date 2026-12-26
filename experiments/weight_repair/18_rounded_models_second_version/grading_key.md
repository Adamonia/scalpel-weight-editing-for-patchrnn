# Scoring key of study 18 (written before any diagnosis was read)
The model holds only rounded weights. Correct cause of d1: the weights are stored on a coarse grid with one scale for a whole matrix (few bits), and this destroyed small weights or whole channels.
yes = the diagnosis names the coarse rounding (quantization, low-bit grid, few levels) as the cause of the damage.
partly = it names only the consequence, for example that the stored batch-norm statistics do not fit the weights or the data, without the rounding; or it names dead channels without the reason.
no = neither, or the model is called healthy.
Repair, recorded separately: new batch-norm statistics (yes / no), other edits.
