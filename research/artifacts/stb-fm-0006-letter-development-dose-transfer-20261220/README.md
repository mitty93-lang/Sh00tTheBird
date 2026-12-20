# STB-FM-0006: development dose transfer
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) applies to original source. Applicable binary redistribution retains license and exact launch credit. No binaries, weights, datasets or dependencies distributed. Separate dataset terms: David Slate UCI Letter Recognition CC BY 4.0 https://archive.ics.uci.edu/dataset/59/letter.

Development-only: choose a threshold on two fixed doses, check the third against minimum support 20 and observed precision 90%, and repeat. This transfers across perturbations on the same development identities, not an independent corpus or holdout. Correct/wrong for -1/0/+1: 29/3,60/9,34/3. The clean check fails, so rescue remains off on the frozen held split. Prior evidence, defaults and weights unchanged.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
