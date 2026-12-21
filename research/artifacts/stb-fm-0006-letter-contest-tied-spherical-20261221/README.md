# STB-FM-0006: spherical loss for role-tied contest scoring
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Train the role-tied classifier with spherical probability loss: one minus the probability of the true label divided by the Euclidean length of the probability vector. This rewards probability assigned to the true contender relative to the concentration of the distribution. Same out-of-fold training identities, covariates, regularization, independent calibration and frozen held-out evaluation. The analytical gradient matches centered finite differences; the uniform-probability score matches its exact formula.

Common development support at 90% precision was 17, versus 21 for Brier and log loss. The minimum was 20, so no cutoff or held additions. No changes to weights or defaults.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 17, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
