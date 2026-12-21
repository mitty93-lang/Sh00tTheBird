# STB-FM-0006: preference-only ridge in tied contest scoring
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Scale only the antisymmetric preference block by one half, equivalent to quadrupling its ridge penalty in original coordinates. This tests stronger control of the nominee-versus-rival log odds without imposing a new penalty on evidence that either letter is correct. Reversal still swaps roles exactly. Hard log loss, OOF training identities, weights per identity and independent development/held gates remain the same.

Common development support at 90% precision was 18, versus 21 ordinary log-loss tying and 17 for the previous smoothing candidate. Minimum support is 20, so no cutoff or held admissions. No model promotion, weights or defaults changed.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 18, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
