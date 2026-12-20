# STB-FM-0006: symmetric out-of-fold rival-pair calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch credit. No weights, data, binaries or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Add one regularized unordered confusion-pair effect to the separate nominated and rival-letter offsets. This shares information across the same pair of letters irrespective of which of the two is nominated. Fit only on the same out-of-fold training cohorts. Development cutoff retains 20 decisions and 90% precision per dose, and held data is evaluation-only. Synthetic doses reuse identities. No default or model weight change.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [38, 6], "-2": [53, 7], "0": [23, 6], "1": [35, 9], "2": [54, 6]}, "dense": {"-1": [7, 3], "-2": [14, 2], "0": [3, 3], "1": [7, 3], "2": [19, 4]}, "mild": {"-1": [28, 2], "-2": [34, 5], "0": [18, 3], "1": [25, 5], "2": [36, 4]}}, "threshold": 0.7936772833697575, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 653, "fit_identities": 610, "fit_rows": 835, "support_ceiling": 22}}`
