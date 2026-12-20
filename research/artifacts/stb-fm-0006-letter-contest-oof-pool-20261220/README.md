# STB-FM-0006: identity-balanced pooled OOF regimes
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers first-party source. Applicable executable redistribution requires full license and exact launch attribution. No weights, binaries, data or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Pool the authentic two-fold and three-fold training-only evaluations, checking that frames cover the very same training identities once in each OOF regime. Give each original identity one total unit across regimes and repeated stress doses, and fit the already defined symmetric confusion score. The original disjoint development partition selects cutoff with unchanged 20 and 90%-precision thresholds per dose. Held decisions are only evaluation, and held doses share identities. No defaults or weights change.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [43, 6], "-2": [57, 7], "0": [25, 6], "1": [43, 7], "2": [57, 9]}, "dense": {"-1": [8, 3], "-2": [16, 2], "0": [4, 3], "1": [10, 3], "2": [20, 5]}, "mild": {"-1": [32, 2], "-2": [38, 5], "0": [19, 3], "1": [33, 5], "2": [41, 7]}}, "threshold": 0.818169416918672, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1266, "fit_identities": 1044, "fit_rows": 1589, "negative_fit_weight": 190.01666666666665, "positive_fit_weight": 853.9833333333333, "support_ceiling": 20, "total_fit_weight": 1044.0}}`
