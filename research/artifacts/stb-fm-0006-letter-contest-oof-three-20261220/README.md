# STB-FM-0006: three-fold symmetric letter calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistributions require full license and exact launch attribution. No weights, binaries, raw data or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Freeze the symmetric confusion calibration architecture and change OOF training scores from two equal folds to three deterministic identity folds. Every scored training identity stays out of its three source heads. Those nine auxiliary heads are research inputs, not a model release. The original development cohort alone selects cutoff at unchanged support 20 and 90% precision per dose. The same untouched held identities evaluate only; synthetic doses reuse identities. Defaults and weights stay unchanged.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [44, 8], "-2": [56, 10], "0": [21, 6], "1": [41, 7], "2": [58, 10]}, "dense": {"-1": [7, 4], "-2": [15, 4], "0": [3, 3], "1": [9, 3], "2": [20, 6]}, "mild": {"-1": [32, 4], "-2": [36, 7], "0": [14, 4], "1": [30, 6], "2": [38, 9]}}, "threshold": 0.8125951909945546, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 613, "fit_identities": 558, "fit_rows": 754, "support_ceiling": 23}}`
