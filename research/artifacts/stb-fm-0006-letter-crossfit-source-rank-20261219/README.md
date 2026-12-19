# STB-FM-0006: cross-fitted rescue calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) applies to original source. Applicable binary distributions retain the complete text and display the exact author credit at launch. No binaries, weights, datasets or dependencies redistributed. Dataset: David Slate UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. Third-party grants remain separate.

A logistic margin calibrator uses only development and three source-identity-disjoint partitions before choosing a cutoff. Development eligibility 82/77/92 across fixed doses. No cutoff met minimum 20 and 90% precision in every dose on out-of-fold predictions. Therefore the 3,597 frozen held identities gain zero acceptances, and incumbent outputs, thresholds, weights and defaults stay unchanged. Earlier aggregates are preserved exactly.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
