# STB-FM-0006: glyph-bucket rescue
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION). Applicable binary distributions retain complete license and display required attribution at launch. No binaries, trained weights, dependencies or dataset distributed here. Third-party grants stay separate; David Slate UCI Letter Recognition is CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter.

Predicted A–M and N–Z are calibrated separately under a fixed per-dose rule: at least ten eligible examples and 90% development precision, with no held tuning. Only A–M qualifies. Frozen full correct/wrong additions -2,-1,0,+1,+2: 24/4,18/6,18/2,18/2,19/1. Negative doses miss 90%, so no model, defaults or weights promotion. Multiple stress conditions reuse held identities. This is the 01:23 cycle from last published 00:23; the interrupted 00:53 staged outcome is not published or counted.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip. Original source and aggregate evidence only.
