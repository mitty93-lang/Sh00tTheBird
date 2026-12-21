# STB-FM-0006: Brier training loss for the role-tied classifier
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Test the sum of squared differences between three softmax probabilities and the one-hot training target, instead of log loss. Both use the same input representation, identity weighting, regularization, and role-reversal symmetry. The bounded training loss reduced the dominant penalty for confidently wrong data points. Analytical derivatives were checked against independent centered differences. No development or held data enter fitting.

Common development support was 21 at 90%, matching the original tied log-loss control. Frozen full held correct/wrong at offsets -2 through +2 was 56/9, 40/8, 22/6, 44/10, 53/11. The neutral condition removed one error at equal correct count, but the other conditions failed to improve on the log-loss control. None reached 90%. No promotion or deployed changes.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [40, 8], "-2": [56, 9], "0": [22, 6], "1": [44, 10], "2": [53, 11]}, "dense": {"-1": [7, 5], "-2": [15, 3], "0": [3, 3], "1": [9, 5], "2": [19, 7]}, "mild": {"-1": [32, 4], "-2": [37, 7], "0": [17, 4], "1": [32, 7], "2": [38, 7]}}, "threshold": 0.7945807546273106, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 21, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
