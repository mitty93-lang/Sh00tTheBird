# STB-FM-0006: identity-disjoint contested-letter calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable binary redistribution requires full license and exact launch credit. No bins, raw data, weights or dependencies redistributed. UCI Letter Recognition by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Keep the previous contested-label eligibility. Fit one logistic score for four rival-relative features solely to development identities at index mod 3 = 1. Choose one cutoff only from the disjoint remaining development identities, preserving 20 decisions and 90% precision per dose. No refit after selecting the cutoff. Frozen held labels are evaluation-only and synthetic doses reuse identities. No model weight or serving default changes.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "identity_disjoint_calibration": {"calibration_identities": 64, "calibration_rows": 87, "calibration_rows_by_dose": [27, 21, 39], "fit_correct": 44, "fitted_identities": 35, "fitted_rows": 49, "support_ceiling": 3}, "threshold": null}`
