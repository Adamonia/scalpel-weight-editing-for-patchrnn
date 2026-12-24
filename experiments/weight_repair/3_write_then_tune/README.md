# 3. Write first, then tune
Question: does an edit before fine-tuning save labels? Plan: `PROTOCOL2.md`. Results: `results2.txt`.

Result: negative. On the confirmation language (Spanish) the method failed its rule for all three representations (for example 3 labels for each
intent, against a dictionary and tuning: word -0.28, p = 0.74; subword -1.93, p = 0.11; character -4.69, p = 0.00003; all Holm-corrected).
