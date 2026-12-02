# Translation evaluation examples

`eval-v1.tsv` is a small, hand-written Russian and English parallel text set for exercising a translation model's input and output handling. Each row gives the same meaning in both languages. The examples cover short and long input, punctuation, names, numbers, and negation.

The sentences were written for this repository and do not come from FLEURS, FLORES, or a model output. They contain no audio, Wavo transcripts, or third-party text. Treat them as smoke-test examples, not a representative quality benchmark. Add licensed public references and paired Wavo transcripts in a later revision when the selected translation model and evaluation method are settled.

Run `scripts/translation-eval.py check` to validate the versioned fixture's columns, unique IDs, and text fields.
