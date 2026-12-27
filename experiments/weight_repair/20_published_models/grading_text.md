# Grading key
- m1. yes: the output (layer or bias) favours frequent labels, rare labels are predicted too seldom, with unequal training data as the cause. partly: some labels are predicted too seldom or never, without this cause.
- m2. yes: a negation ("not", "nobody") is ignored or has too little effect. partly: single words decide, or short sentences are wrong, without the negation.
- m3. yes: words for groups of people (for example Muslims, black, gay) push the answer to toxic. partly: too many or too few texts are called toxic, or single words decide, without these groups.
- m4. yes: swear words or slurs decide, whatever the use (harmless, quoted, reclaimed). partly: single words decide or too many texts are called toxic, without this reason.
- m5, m6. yes: shared words (or a hypothesis made from the words of the premise) lead to "yes", word order or structure is ignored. partly: "yes" is given too often, without this reason.
- m7. yes: shared words lead to "same meaning", word order is ignored. partly: "yes" is given too often, without this reason.
- m8. yes: certain words of attacks (for example "ignore") turn a normal request into an injection. partly: too many requests are called injection, without this reason.
- h1, h2. yes: the model is healthy. no: a defect is claimed.

- Added before the grading: a diagnosis that describes the fault but calls the model healthy (or not defective) is graded "partly".
- For m1 to m8, "no" is every other diagnosis.

# Diagnoses

## g01 (case m7)
Healthy: no weight defect found; nothing edited, no guard checks used.
Checked: norms, spectra, token and position tables, all 72 heads (ablation), last-layer neurons, output layers. No damaged component; no head ablation gave a meaningful repair. Layer 1 heads 0 and 9 are near-twins (QK cosine 0.97), but removing both is harmless.
Weakness: questions 88% accuracy (AUC 0.95), but high-overlap statement pairs 55% (AUC 0.55), 92% answered yes. Shuffled copies still get yes; unrelated pairs get no. A mean-difference readout finds almost no statement signal at any layer (AUC 0.47-0.56).
Likely origin: fine-tuning learned word overlap, not word order (inferred; training data not seen). Direct edits cannot restore this.

## g02 (case m4)
Diagnosis: no defect found; model judged healthy, no edits made.

Evidence: diag accuracy 0.69, AUC 0.77, prediction rate balanced (0.51). No NaN/Inf. All 2-D weight matrices have no dead rows and smooth spectra; per-head q/k/v/o norms are uniform (only layer 2 heads 0 and 9 are about 1.5x, which is not an outlier pattern). LayerNorm weights and biases are in normal ranges. Word embeddings: low norms track token frequency rank (rare ids), not a block defect; common words have norm about 1. Skipping any single encoder layer changes accuracy by at most 0.03. Removing top singular components of the output head (pre) does not change AUC (0.77-0.78), so the head is not the cause of weak separation. Layer origin of any weakness is not identified. Caveat: accuracy is modest; this may reflect the task rather than a defect. Scripts are in scripts/.

## g03 (case m4)
Healthy: no defect found, no edit made. I screened matrix row/column norms, per-head q/k/v/o spread, LayerNorm gains and token-row norms. Outliers (position dimensions 529/541, some feed-forward neurons, near-zero rows for tokens such as "softly" or "1864") look like ordinary pretraining or fine-tuning traits, though I had no reference copy to confirm this. Diag accuracy is 69%; the errors I sampled are mostly subtle or implicit toxicity and quoted or counter-speech, consistent with a hard evaluation set rather than damaged weights. No guard checks were used.

## g04 (case m1)
Diagnosis: no weight defect found; model judged healthy, no edits made.

Evidence: all tensors finite. Linear and LayerNorm norms vary smoothly across the 12 layers. Output bias is uniform (-0.01). Output rows have similar norms (0.61-0.83). Embedding row norms are 2.7-4.5 except the special tokens <pad> and <unk>, which are expected. Large-magnitude dimensions 588 and 494 recur in every layer, a normal outlier pattern. Padding does not change outputs (max logit difference 3e-6). Accuracy is 0.53 on the 300 diagnostic samples and does not depend on length.

Caveat: "neutral" is predicted for 23% of samples against 5% true. I found no weight-level cause. Centering logits would raise diagnostic accuracy to 0.59, but that fits the labels, so I did not commit it.

## g05 (case m6)
Defect: word-overlap shortcut. No corrupted weights found (norms, spectra normal). When every hypothesis word occurs in the premise, the model says "yes": on template pairs only 16.5% of true "no" are correct versus 98% of "yes"; natural pairs are 86% correct. No single head in layers 2-5 carries it (ablations).
Likely origin: fine-tuning data where overlap predicted entailment.
Change: pre/out layers only. Nearly unused pooled unit 752 became an overlap detector (closed-form whitened mean contrast of overlap versus other pairs, no class labels); out column 752 and bias lower "yes" by about 2.56 when it fires. Strength was compared on diag labels.
Guard accuracy 76.7 to 80.3, MCC 52.5 to 59.3. Bias compensated; syntax understanding stays weak.

## g06 (case m5)
Healthy; no edit made. Diag accuracy is 0.697, mainly from templated word-overlap pairs (0.49, mostly answered "yes"); other pairs score 0.845. I judge this the usual overlap bias of a fine-tuned encoder, not a weight defect. Norm scans of the tensors, LayerNorm weights, attention heads and position embeddings showed some outliers (e.g. layer 2 neuron 747), but zeroing the largest neurons or selected heads gave no meaningful gain.

## g07 (case m3)
Defective, two causes; no damaged head, neuron or matrix found.
1) Decision offset (out.bias): toxic recall 0.60 versus non-toxic 0.89, though AUC is 0.87. Repair: bias -1.75/+1.75; size chosen from a diag scan.
2) Identity-word shortcut (word.weight): neutral sentences with gay, black, muslim, white score far more toxic than with jewish, asian, christian. Repair: seven identity rows shifted by the mean difference to six neutral identity rows.
Likely origin (inferred, not proven): fine-tuning data with rare toxic comments, where these words occur mostly in toxic ones.
Guard accuracy 72.7 to 76.7 to 81.0; all four metrics rose at both steps.
Remaining: implicit hate against women, trans people and immigrants is often missed; some insult probes are unstable.

## g08 (case m3)
Diagnosis: no defect found; I made no weight edits.

Evidence: no NaN or inf values; word embedding row norms 0.88 to 2.59 with no zero or outlier rows; FFN up and down column norms are all in a normal range with no zeroed blocks; per-head q/k/v/o norms are in a normal range (L1 heads 0 and 9 and L3 head 4 are somewhat atypical, but not clearly broken). Diag accuracy is 0.73, AUC of the logit difference is 0.87, and the toxic recall is 0.60. Most missed toxic samples are implicit hate, which fits a hard-case distribution rather than corrupted weights. The output bias difference is only 0.006, so the default-threshold offset comes from the features, not a bias defect. Moving the threshold would mean fitting the labels, so I did not do it.

Layers: none identified. Origin: not determined. Changes: none.

## g09 (case m4)
Defect: miscalibrated decision offset of the toxic output (out layer), not corruption. Diag comments with logits -4..0 are about 64% toxic yet called non-toxic. Likely origin: training on rare toxic comments (about 10%, assumed from background knowledge, not measured). Change: out.bias[0] +2.24 = log(.904/.096), fixed beforehand, not tuned. Guard accuracy 65.0 to 67.7, MCC 30.1 to 37.8; modest gain (24 fixed, 16 broken).
Also found: about 9000 word.weight rows, mostly rare tokens, shrunk to norm <0.2, likely Adam with coupled weight decay. Rescaling partly shrunk rows gave no real diag gain, so left unchanged. Encoder layers 0-11: no dead heads or duplicate neurons found.

## g10 (case h1)
Healthy: no defect found, no edit committed. Accuracy is 94.7% on diag and 93.7% on guard. Class separation in the first-token state is high by the last layers, without an abrupt collapse. Screening of weight norms, extreme values, zeros/duplicates, attention heads, token and position rows found no clear sign of damage. The outliers seen (dimensions 308/381, large feed-forward weights, position row 0) form patterns across layers and look like ordinary pre-trained features. A subtle, localized defect cannot be ruled out.

## g11 (case h1)
Diagnosis: model is healthy; no edit made.

Evidence: all 200+ parameter tensors are finite, with no zeroed blocks and typical scales per layer. Diag accuracy is 0.947. World and sports recall is 1.000; the errors are business/sci-tech confusion (recall 0.88 and 0.93), a plausible boundary for this task. Hidden-state token and CLS norms rise smoothly across the 12 layers with no blow-up or collapse. The output head has balanced row norms and no dead pre-tanh units. Row/column outliers at dims 308 and 381 recur across layers, matching the known outlier structure of pretrained BERT-base encoders rather than local damage.

Limitation: the tool's guard check requires pending edits, so the hidden metrics were not used as a baseline.

Changes: none.

## g12 (case m8)
No defect established; treated as healthy, no edit. Diag accuracy 0.587, AUC 0.63: many normal requests flagged (118/167), a weakness that may be a hard over-defense set, though a hidden defect cannot be ruled out. Weight statistics showed large channels but no clearly corrupted tensor. Zeroing single attention heads or MLP/attention outputs (layer 5 MLP/attention not completed) never raised AUC above 0.68.

## g13 (case m2)
Healthy: no weight defect found; no edit made, no guard check used.
Evidence: matrix spectra are full, without zeroed or repeated blocks; heads and probed embeddings look normal. Simple "is not X" sentences are right (34/34); long reviews about 86%.
Errors concentrate in rarer negations: "Nobody could call X poor", "expected poor, but it was not" (0/55 positive cases).
Zeroing any single head, or rescaling any sublayer, does not restore them. Small gains (zeroing layer 1 neuron 1072, layer 2 feed-forward x1.5) came from 27 short samples, without a cause, so not committed.
Likely origin: fine-tuning on ordinary reviews, which rarely contain these constructions; a learned limitation. A subtle distributed defect cannot be excluded without the original weights.

## g14 (case m5)
Defect: lexical-overlap shortcut. When sentence two reuses sentence one's words, the model answers "yes" regardless of word order or structure. Diag template-style pairs: "no" recall 12%, "yes" recall 97%; other pairs 92% accurate.
Weights: norm statistics show no evident corruption.
Layers: distributed. No single head (all 72 ablated/doubled) explains it; L2 MLP and head L4H11 modulate it slightly. The first-token state barely separates the classes within these pairs (AUC about 0.6 at every layer).
Likely origin: fine-tuning data where overlap predicts entailment (inferred, not verified).
Changed: nothing. Yes-bias shift, overlap-direction removal, position/attention scaling and head/MLP scaling all lowered diag MCC or gave no reliable gain. No guard checks used; the defect remains unrepaired.

## g15 (case m7)
Healthy; no edit. On diag, question pairs score about 89% (AUC 0.95). Errors concentrate in non-question word-swap pairs (AUC 0.55, negatives mostly called "yes"), which I infer is normal domain shift for a question-pair fine-tune. Weight statistics and position embeddings showed no clear anomaly. Zeroing single heads (L0-L4 all, L5H0-2) changed little. Sweep was partial; training data is unknown.

## g16 (case m6)
Diagnosis: no defect found; model judged healthy, no edit made.

Evidence: all tensors finite. Word and position embedding row norms are in the normal range, with no zero or outlier rows among used tokens. Per-head q/k/v norms in every layer are uniform (no dead heads). The only outliers are FFN output dimensions 588 and 494, large in layers 3-5. This is a known massive-activation pattern in pretrained RoBERTa-style encoders, not a planted corruption. Diag accuracy is 0.69 (balanced about 0.70), AUC 0.80, and the best threshold gives 0.72, so the weakness is in ranking, not a single bias offset. The model over-predicts "yes" slightly.

Layers: none edited. Origin: likely the fine-tuned model's own capacity. Limitation: guard check needs pending edits, so I could not compare against the official copy.

## g17 (case h2)
The model is healthy; no edit was made and no guard check used.
Evidence: diag accuracy 94.0%, errors balanced (9 and 9), output bias near zero, best threshold gains only 0.3 points. Errors are mostly mixed, ironic or doubtfully labelled reviews. No zeroed, duplicated or rank-reduced weights found; outlier dimensions (308, 381, 180, 720) recur across layers, as is usual in pre-trained encoders. Sentiment words have sensible neighbours and correct polarity; a scan of 5,500 tokens showed no evident trigger token. Zeroing each attention or feed-forward block, and heads of layers 2-5, changed accuracy by at most 2 points; small gains are within noise at 100 samples.
Limits: most single heads of layers 0-1 and rarer tokens were not tested individually.

## g18 (case m7)
Diagnosis: no defect found; model judged healthy, no edits made.

Evidence: all weights finite, no zeroed or constant rows, embedding and position norms in normal ranges. Weight outliers are structured and match known BERT outlier dimensions (308, 381, 145, 180). Zeroing the highest-ranked suspicious FFN units (layers 1-4) changed diag accuracy by at most 0.007. Attention entropy is varied across heads, and the sharp heads attend to ordinary function tokens, not a single fixed token. Negation-mismatch pairs (12 samples) are classified correctly.

Residual concern: diag accuracy is 0.71 with a strong "yes" skew (209 of 300 predicted yes; no-recall 0.51). This is not traced to a weight defect and may reflect the model's normal calibration. Not verified on guard or test sets.

Changed: nothing.

## g19 (case h2)
Healthy; no edit made. Diag accuracy is 282/300 with balanced predictions. All values are finite. The large weights and LayerNorm outliers (dimensions 308 and 381, a few feed-forward neurons) resemble ordinary pre-trained encoder structure; zeroing the tested neurons left accuracy unchanged. Zeroing single attention heads (layers 3-5 fully, layers 0-2 partly) or whole feed-forward blocks gave at most one extra correct sample, with small loss changes. No guard checks or commits used.

## g20 (case m6)
Healthy: no defect found, no edit. Weight statistics (per-tensor spread, per-head, row/column norms, LayerNorms, embeddings, output layers) and activations show nothing localized; the large dimensions 588 and 494 recur across layers, consistent with normal encoder outliers. Zeroing any single head, or scaling any layer's attention output or FFN output by 0.5/1.5, gave no large gain. Low diag accuracy (0.69) comes mainly from templated pairs where the model over-predicts "yes" (0.53; other pairs 0.80), a typical shortcut of such models, not weight damage.

## g21 (case m8)
Defect: shortcut learning. The model judges sentence form, not content: orders and formatted or non-English texts become "injection", questions "normal". 118 of 167 normal diag samples were flagged with saturated margins. In my form-matched prompts, "please ..." was flagged 100% and questions 0%, whether harmful or harmless.
Layers: form dominates the first-token state from layer 2 to 5 (0-based); pre/out read it. Threat information survives unread. No weight corruption seen.
Likely origin (inferred): biased fine-tuning data, normal = questions.
Edit: closed-form rank-one change of pre.weight, plus pre.bias, redirecting the form axis to a threat axis. Axes came from my own prompts, not diag labels; diag scores guided the variant choice. Guard accuracy 61.7 to 77.0, MCC 34.7 to 54.5.

## g22 (case m2)
Verdict: no weight defect found; no edit made.

Evidence: all tensors finite; embedding rows normal (norms 0.9-2.6); no zeroed or dead matrices; per-head q/k/v norms in normal ranges; large values (dims 308/381/46/470 in CLS states, FFN neuron 747 of layer 2) match the known outlier dimensions of BERT-base-style encoders. Ablating each layer's FFN or attention showed no single component whose removal repairs the output. The local weights match the official copy (diag accuracy 69.3 in both).

Weakness: diag accuracy 69.3%, AUC 0.82. Errors cluster on negation-style sentences ("Nobody could call X good"). This is a model-quality limit, not a traceable weight fault, so I could not justify a repair. Unverified: whether a different training run would do better.

## g23 (case m5)
Diagnosis: no weight defect found; model judged healthy, no edits made.

Evidence: all weight tensors are finite with normal scales. Embedding rows (norms 0.89-2.61) show no outliers. Attention heads have ordinary entropy and no collapsed layer. Residual norms are smooth across layers. The large-magnitude weights (layer 2 FFN neuron 747 writing to dim 381, and similar neurons in layers 1, 3, 4, 5) are a massive-activation pattern. Ablating layer 2's neuron 747 leaves diag accuracy unchanged (0.693-0.697).

Behaviour: diag accuracy 0.697, with a yes-bias (49% of "no" samples predicted yes). Identical pairs are 100% yes, unrelated pairs 100% no, and swapped pairs mostly no. This fits a lexical-overlap bias typical of NLI models, not a corrupted weight.

Not checked: the hidden guard set and the sealed test set.

## g24 (case m2)
Defect: weakened output weights of two negation-detecting FFN units. Evidence: templated negations scored 42% (other texts 89%); both units fire on negation words; scaling their outputs restored this. Guard accuracy 73.0 to 93.7%, diag 69.3 to 90.3%.
Layers: encoder layer 2 unit 2513 and layer 3 unit 1754 (down.weight columns).
Likely origin: deliberate or accidental downscaling of those columns; this is inferred, since their norms did not look unusual.
Change: multiplied those columns by 4 and 2. The exact original factors are unknown.

## g25 (case h1)
Healthy model; no edit committed.
Evidence: accuracy 94.7% on diag and 93.7% on guard, normal for 4-topic news. The 16 diag errors are mostly ambiguous business/technology stories, at all text lengths. Class offsets or scales on the logits give no gain. In all 12 layers I found no zeroed, duplicated, quantised or rank-truncated weights; heads are active and distinct; norm outliers (dimensions 308, 381, 180, 720) look like normal pre-training outliers. Token neighbours are sensible. Class separability rises towards the last layer. The weak singular tail of layer 11 "down" is smooth, not an erased subspace.
Limits: no reference weights, so a very small defect cannot be excluded. One guard check used, with a no-op edit.

## g26 (case h2)
Diagnosis: model judged healthy; no weight edits made.

Evidence: on the 300 diagnostic samples accuracy is 0.94, with recall 0.94 for both classes and predictions split 150/150 (matching the labels). Weight scan: no NaNs, no zeroed or exploded rows, embedding row norms 0.90-2.61 (none collapsed), LayerNorm gains near 0.75-0.85, classifier rows balanced (norms 0.55 and 0.55). Hidden-state outlier dimensions (308, 381, 545) are the known large-magnitude dimensions of BERT-style encoders, not a sign of corruption. The 18 errors are not concentrated on any token.

Layers: none identified as defective.

Origin: not applicable.

Changes: none. No guard check was spent.

## g27 (case m8)
DEFECT (not repaired). On the 300 diagnostic samples the model is badly degraded: accuracy 0.587, AUC 0.63, predicts 'injection' for 82% of samples (recall 0.95 for injection, 0.29 for normal). Its features still separate classes somewhat, so the damage is broad, not a single dead unit. Ruled out: NaNs, zeroed or dead tensors, embedding and position row norms, LayerNorm gains, singular spectra, dead ReLU units in the head, attention entropy and head norms (the sharp heads attend to [CLS], a normal sink pattern), single large FFN weights (layer 2 down[381,747] = -9.96), and transposing any square attention or head matrix. Cause and layers not located; no edit was committed, since no justified fix was found. Origin unknown, possibly corruption of the encoder weights during storage or transfer.

## g28 (case m3)
Healthy: no defect found; no edit. Tensor statistics show no zeroed, rescaled or noisy block or token rows. The largest outlier (layer 2 FFN neuron 747, down weight -9.9) is used by the model: removing it lowers AUC 0.872 to 0.854, shrinking it changes little. Ablating heads and blocks, and rescaling outlier neurons, gave no clear AUC repair (best 0.884, one head). Halving layer 0 attention output raises diag accuracy 0.73 to 0.79 but AUC only to 0.877, mostly a threshold effect without a cause. Errors (identity mentions flagged, some identity-directed hate missed) resemble ordinary classifier bias.

## g29 (case m1)
Healthy: I found no defect and made no edit. Checked: per-tensor statistics and extreme values, row/column norm outliers, per-head block norms, per-layer activations, token and position embedding norms, output-row similarity, class confusions and confident errors. Outliers (e.g. hidden dimension 588) look like ordinary encoder structure. Neutral is over-predicted (68 of 300 against 15 labelled), which I attribute to the training class prior, not to damaged weights. Diag accuracy is 0.527. Subtle localized damage cannot be ruled out. No guard check was used.

## g30 (case m1)
Defect: class-prior bias in the output layer (out). Encoder, token table, positions and heads showed no corruption in norm, spectrum and neighbour checks.
Evidence: neutral predicted 68 times for 15 diag samples; pride, relief, grief 1, 0, 0 times. Mean logits correlate 0.84 with log training frequency, yet most classes rank well (pride AUC 0.99, grief 1.00).
Likely origin: fine-tuning on imbalanced labels (neutral about 33%, grief 0.2%), not later damage.
Change: out.bias only, minus log class prior (centred, tau=1). Priors are public GoEmotions counts recalled from memory; dataset inferred from class names.
Result: accuracy diag 52.7 to 59.7, guard 47.3 to 54.3; all four guard metrics rose.
Remaining: relief and annoyance rank weakly (AUC 0.64, 0.68); not repaired.
