# STB-FM-0006: normalized source percentile
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) for original source. Applicable binaries must retain the license and launch attribution, though none are distributed here. Third-party grants unchanged. Dataset separately CC BY 4.0: David Slate UCI Letter Recognition, https://archive.ics.uci.edu/dataset/59/letter. Only original source plus aggregate evidence included.

Score each agreeing head against its own clean-development margin distribution, then use the weakest percentile. Dev-only threshold .07921714818266543; 251 eligible source-condition observations. Frozen full-roster correct/wrong additions at -2,-1,0,+1,+2: 45/5, 41/8, 36/2, 35/2, 44/1. Negative-one misses 90% and some subgroups also miss. No model, weights or default changes. Repeated stress doses reuse the same held identities.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.
