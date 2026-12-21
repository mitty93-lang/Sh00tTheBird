# STB-FM-0006: joint nominee, rival, and neither scoring
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Rather than independently fitting the probability that either role is right and the nominee's chance within that pair, fit all three labels jointly on exclusively out-of-fold training cohorts. Each observation is mirrored with reversed feature order and swapped nominee/rival labels, leaving the neither label unchanged. Each training identity gets one unit of total weight. Inference averages the original and aligned reversed probability vectors, enforcing exact role-reversal symmetry. Candidate eligibility is unchanged. Independent development alone determines a cutoff. The measured held benchmark, previous checkpoints, weights, and serving defaults stay unchanged.

Common development support at 90% precision increased from 9 to 16, still below the unchanged minimum 20. No cutoff or new held admissions resulted. An empty admitted set is not a held accuracy measurement.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 16, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
