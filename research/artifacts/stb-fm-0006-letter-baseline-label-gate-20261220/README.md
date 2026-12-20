# STB-FM-0006: baseline label preserving rescue
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers first-party source. Applicable executable distributions must retain full license and exact launch credit. None are packaged. Separate third-party grants; David Slate UCI Letter Recognition CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter.

Reject a rescue if it would change the already-abstaining fused baseline's top label. Keep the pre-existing triple agreement and percentile rank. Development still had 251 eligible observations and the same threshold as clean-reference rank. Every held cell retained the same aggregate results. Full correct/wrong across -2/-1/0/+1/+2: 45/5,41/8,36/2,35/2,44/1. No weights, defaults or promotion. Earlier results unchanged, dose cells repeat identities.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
