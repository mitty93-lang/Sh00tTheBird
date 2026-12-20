# STB-FM-0006: smooth worst-training-dose calibration
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No weights, raw data, binaries or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Fit the same symmetric contender features on identity-balanced original OOF pooled inputs. Change only loss aggregation: soft maximum of three within-dose weighted average logistic losses, with multiplier 4 and fixed L2 regularization. This penalizes deterioration on a training dose without tuning anything on held outcomes. Original disjoint development support 20 and precision 90% per dose remain binding; held cases evaluate only and perturbations reuse identities. No change to defaults or weights.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1266, "fit_identities": 1044, "fit_rows": 1589, "support_ceiling": 11, "total_fit_weight": 1044.0, "training_dose_weights": [406.41666666666663, 262.4166666666667, 375.1666666666667]}}`
