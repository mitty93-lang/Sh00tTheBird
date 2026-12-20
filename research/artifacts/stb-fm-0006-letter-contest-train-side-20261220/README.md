# STB-FM-0006: training-side contested calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable distribution requires full license and exact launch credit. No model weights, data, binaries or dependencies are redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Use the three existing heads to score contested examples from training identities and fit the earlier four-feature logistic model there, rather than reserving part of the calibration pool. Those first-stage predictions are in-sample for the classifier heads, not independent performance estimates. Use the entirely disjoint original development set to select one cutoff, with unchanged support 20 and 90% precision per dose. Held labels are evaluation-only, and doses reuse identities. No default or weights changes.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 22, "fit_identities": 22, "fit_rows": 22, "support_ceiling": 0}}`
