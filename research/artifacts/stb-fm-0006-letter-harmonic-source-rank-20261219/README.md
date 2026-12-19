# STB-FM-0006: harmonic three-source margin ranking
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION). Applicable binary distributions retain this text and display the exact author attribution at launch. No binaries, trained weights or original data are included. Third-party terms preserved separately. UCI Letter Recognition by David Slate, CC BY 4.0 (https://archive.ics.uci.edu/dataset/59/letter).

For prior three-head agreement, rank the source margins by harmonic mean. Dev-only cutoff .1291946308724832, 251 eligible source-condition observations. Full held -2/-1/0/+1/+2 added correct/wrong: 46/5,45/8,44/7,43/4,50/1; clean and negative-one miss 90%. No promotion, defaults or weights changes. Original held identities recur across stress conditions. Prior evidence is unchanged.

Replay with Python, NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
