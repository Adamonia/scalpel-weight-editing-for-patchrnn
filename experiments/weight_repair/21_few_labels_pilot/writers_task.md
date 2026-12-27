Work only in the folder FOLDER. Do not open, list or search any other folder, do not use the web, memory or past chats, and do not start other agents.

A trained text classifier makes errors. Your samples will be added to a very small training set, and the classifier will be trained a little more on them. The aim is a higher accuracy on new texts of the same kind as the labelled samples, without losing what the classifier already does well.

Files: input.json (the task, the class names, 30 labelled samples with the correct class and the answer of the classifier). If there is a file diagnosis.txt, it is the report of another examiner who tested this classifier; use it to decide which samples are needed.

Write 200 training samples. Rules: write each sample yourself and make them varied, like real texts of this task; do not fill one sentence pattern with different words and do not generate samples by a program; do not copy the 30 samples or a known dataset; be sure that each label is correct. If a class needs unpleasant texts, mild examples are enough. You decide which kinds of samples and how many of each class.

Save them as FOLDER/samples.json: a JSON list of [text, class name], and for tasks with sentence pairs a list of [[first sentence, second sentence], class name]. Check that the file can be loaded, that it has 200 entries and that all class names are valid. Also write strategy.txt (at most 80 words): which samples you chose and why. Answer only with the word done and the number of samples of each class.
