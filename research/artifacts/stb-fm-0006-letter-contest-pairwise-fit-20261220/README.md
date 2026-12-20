# STB-FM-0006: within-dose pair ranking
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No weights, raw data, binaries or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Fit each correct-versus-wrong comparison within a training dose, not as a pooled correctness classifier. Normalize each dose and weight training pairs by the component identity weights. Fit only on the same licensed pooled OOF training features. The monotone sigmoid is a ranking score, not a correctness-probability claim. The original disjoint dev gate remains 20 and 90% precision per dose; held cases evaluate only. Held perturbations reuse identities. No weights or default model changes.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [43, 7], "-2": [61, 10], "0": [25, 7], "1": [44, 10], "2": [60, 11]}, "dense": {"-1": [7, 3], "-2": [17, 3], "0": [4, 3], "1": [10, 4], "2": [20, 5]}, "mild": {"-1": [32, 3], "-2": [40, 5], "0": [19, 4], "1": [34, 6], "2": [43, 8]}}, "threshold": 0.7354053176157309, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1266, "fit_identities": 1044, "fit_rows": 1589, "support_ceiling": 22, "total_fit_weight": 1044.0, "training_dose_weights": [406.41666666666663, 262.4166666666667, 375.1666666666667], "training_pairs_by_informative_dose": [53808, 37620, 44080]}}`
