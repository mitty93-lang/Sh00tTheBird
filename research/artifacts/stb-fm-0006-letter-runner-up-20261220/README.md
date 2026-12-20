# STB-FM-0006: strict source-A runner-up trial
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) applies to original source. Applicable binary redistribution requires the complete license and exact launch attribution. No binaries, data, weights or dependencies redistributed. UCI Letter Recognition by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Examine a mutually disjoint subset of source-A disagreements: the proposed letter must be A's unique second choice and both B and specialist top choices, preserving the original fused label and excluding baseline acceptances. Select a shared ratio cutoff solely on development doses -1, 0 and +1, requiring at least 20 decisions and 90% precision per dose. Frozen held rows are used only for evaluation, and doses reuse identities. This engineering checkpoint does not change defaults or release model weights.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Development/held evidence: `{"development_eligible": 77, "development_observations": 6438, "eligible_by_dev_dose": [25, 23, 29], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null}`
