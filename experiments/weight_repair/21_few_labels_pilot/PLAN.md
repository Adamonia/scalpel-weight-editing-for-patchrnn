# Study 21: pilot, few labels and training sentences that the agent writes

Written before the first run. This is a pilot on the eight published models of study 20. Their holdout results are already known, so nothing here is confirmatory. If a part is promising, a new round with new models follows, with its own plan.

Question. In study 20 fine-tuning on 300 labels was 8.0 points better than the edits of Opus. Is there a condition in which the diagnosis gives an advantage?

## Part 1. Few labels
- Fine-tuning and a new output layer get 30 diagnostic labels for training and 30 guard labels for the selection of the setting (before: 300 and 300). Three random draws of labels.
- Fine-tuning: last four layers and output layers, learning rates 0.00003, 0.0001, 0.0003, 10 epochs, batches of 8. New output layer: logistic regression, 4 strengths of regularisation. If no setting is at least as good as the unchanged model on the 30 guard labels, the model stays unchanged.
- Go on if the mean gain of fine-tuning (mean over draws, then over models) is below 5.6 points, the gain of the edits of Opus with 300 labels. This shows only that there is room. The edits with 30 labels need new sessions.

## Part 2. Diagnosis plus training
- For each model a fresh Opus agent writes 200 training samples. It gets the task, the class names, the 30 labelled samples of draw 1 with the answers of the model, and the diagnosis that Opus wrote in study 20 (also if it is wrong or says "healthy"). It does not get the name of the model, the source of the data or any result.
- Control: another fresh Opus agent gets the same without the diagnosis. The difference between the two is the value of the diagnosis.
- Fine-tuning on 30 labels + 200 written samples (selection on 30 guard labels, 3 learning rates, 10 epochs, batches of 32), and on 300 labels + 200 written samples (learning rate that was the best for the last four layers in study 20). Compared with fine-tuning on the 30 or 300 labels alone.
- Go on if, on average over the models, the samples with diagnosis are at least 2 points better than the samples without diagnosis and also better than fine-tuning on the 300 labels alone.

## Measures
Accuracy on the holdout part of study 20; also only on the sentences that show the documented fault (as in tabC8_20.py), and for the sentiment model on the 872 sentences of the SST-2 validation part. Exact sign-flip tests over the eight models, two-sided, not corrected (description). All conditions are reported.
