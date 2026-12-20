# STB-FM-0006: direct contested-label margin
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) applies to original source. Applicable executable binary redistribution requires the full license and exact launch attribution. No binaries, weights, data or dependencies redistributed. UCI Letter Recognition by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Allow only a unique source-A disagreement, while preserving B and specialist agreement, the original fused top label, and excluding already accepted baseline rows. Score the weaker of B and specialist margins specifically against A's winning alternative. Avoid imposing a top-three rank on A's non-winning candidate; the test asks whether the proposed winner actually beats A's rival in both corroborating views. Shared cutoff must meet support 20 and precision 90% at each development dose. Frozen held labels are evaluation-only, and doses share identities. No default, model or weights change.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "maximum_development_minimum_support_at_90_percent": 0, "threshold": null}`
