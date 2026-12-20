# STB-FM-0006: widened A rank and support ceiling
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) applies to original source. Applicable binary redistributions require full license and exact launch attribution. No data, binary, weights or dependencies redistributed. UCI Letter Recognition by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Predeclare a broadened candidate pool: source A rank may be second or third (including ties only wholly within those ranks); specialist and B must agree and the original fused label cannot change. Keep the same runner/winner ratio cutoff, 90% development precision and support 20 in all three development doses. Record the exact maximum minimum support achievable with a common cutoff, without relaxing the required 20. Held labels are evaluation-only; doses reuse held identities. No default or weights changes.

Replay Python with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 109, "development_observations": 6438, "eligible_by_dev_dose": [35, 31, 43], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "maximum_development_minimum_support_at_90_percent": 1, "threshold": null}`
