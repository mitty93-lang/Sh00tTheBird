# STB-FM-0006: paired reference identity audit
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) for original source. Applicable binary redistribution retains full text and launch attribution. No binaries, original dataset, weight files or third-party libraries are distributed. Separate data license: David Slate UCI Letter Recognition CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter.

Unlike the previous aggregate comparison, the paired audit matches every additional accepted source identity and predicted letter across the clean and envelope references. All 15 fixed dose/roster combinations agree exactly; full roster additions 50, 49, 38, 37 and 45 for -2/-1/0/+1/+2. Conditions overlap, so don't sum them as independent. No patient, private, or source identities are written to the output. No threshold retuning, deployment, weights or default changes.

Replay Python, NumPy 2.3.5, scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
