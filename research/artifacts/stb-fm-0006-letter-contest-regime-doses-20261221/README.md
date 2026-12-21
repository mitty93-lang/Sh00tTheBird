# STB-FM-0006: equal within-identity OOF regime weights
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Divide each training identity's weight equally across observed out-of-fold regimes, then among observed perturbation levels within each regime and finally among repeated rows. Previously the perturbation levels shared weight without distinguishing regimes. The model form, eligibility, development threshold procedure and frozen held-out data are unchanged. Common support at 90% development precision fell from 21 to 18, below the required 20. No cutoff or held admissions, model promotion, or default changes.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 18, "total_fit_weight": 1044.0, "training_identity_dose_groups": 1487, "training_identity_regime_dose_groups": 1589, "training_outcomes_neither_nominee_rival": [402, 1388, 1388], "training_weight_by_dose": [406.25, 261.25, 376.5], "training_weight_by_regime": [548.0, 496.0]}}`
