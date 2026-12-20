# STB-FM-0006: three-axis runner-up concordance
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable binary redistribution requires that full license and exact launch attribution. No binaries, weights, data or dependencies are redistributed; upstream grants are separate. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

The candidate must be the unique runner-up of A, winner of specialist and B, and original fused label, and must not have passed the existing baseline. Rank each of A's runner-up/winner ratio, the specialist's top margin, and B's top margin against the same eligible clean-development pool. The weakest strict percentile sets score. Select one support-20/90%-precision cutoff across development -1,0,+1 conditions only, compare to prior one-axis check, and do not fit on held outcomes. Held conditions reuse identities. Model weights and defaults remain unchanged.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 77, "development_observations": 6438, "eligible_by_dev_dose": [25, 23, 29], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null}`
