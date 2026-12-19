# STB-FM-0006: geometric source-margin ranking
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION). Applicable binary redistribution must retain the license and show the exact author attribution at launch. No binaries, weights or datasets included. Dependency licenses stay separate. UCI Letter Recognition by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

This study keeps three-head agreement but ranks the candidate by the geometric mean of the three source margins. A common cutoff chosen only from 251 eligible development observations across -1,0,+1 requires at least 20 samples and 90% observed precision in each development dose. Cutoff 0.1560181747. Frozen full held additions correct/wrong at -2/-1/0/+1/+2: 46/4,41/10,37/7,46/3,47/1. The clean and -1 cells miss 90%. No deployment, weights or default changes. Held doses overlap in source identities.

Replay with Python, NumPy 2.3.5, scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
