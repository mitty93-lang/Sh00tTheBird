# STB-FM-0006: identity-weighted out-of-fold contested calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistributions require full license and exact launch attribution. No weights, data, binaries or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

The two-fold out-of-fold model gives every original fitting identity one total unit of evidence, irrespective of repeat eligible synthetic doses. Same frozen architecture and fitting cohort; the difference is frequency weighting, not a change to eligible predictions. Calibration remains on the original disjoint full development set and must meet the unchanged support 20 and 90% precision in each development dose. Held labels evaluate only and doses share identities. No default or model weight change.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 653, "fit_identities": 610, "fit_rows": 835, "negative_fit_weight": 118.0, "positive_fit_weight": 492.0, "support_ceiling": 11, "total_fit_weight": 610.0}}`
