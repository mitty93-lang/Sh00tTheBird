# STB-FM-0006: entropy confidence ranking
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION). Applicable executable redistribution requires the exact launch attribution and full license. None included. Data and dependencies are separate: David Slate UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter.

Normalize the entropy complement of each source distribution against clean development, retaining the weakest normalized score. Dev-only threshold .05684995340167754 on 251 eligible source-condition observations. Held full additions across -2/-1/0/+1/+2: 58/10,44/10,43/9,59/8,46/6 correct/wrong. Fewer accepts than squared concentration; all five miss 90% precision. No model, weights or defaults changed. All earlier results intact and held stress conditions share identities.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip. Original source and aggregate measures only.
