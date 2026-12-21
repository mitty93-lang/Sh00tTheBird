# STB-FM-0006: separate pair coverage and conditional letter selection
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

The previous model compared the nomination against its strongest competing A-view letter when one of those labels was correct. It did not estimate how often both were wrong. This checkpoint fits a separate identity-weighted logistic predictor on all eligible two- and three-fold OOF training contests, including 201 rows with neither plausible label correct. It averages the two oriented feature vectors so the coverage score is invariant to which letter is first, then multiplies the result by the previous conditional nominee score. Fitting uses only training identities. The scores are a fixed-ranking hypothesis, not validated population probabilities. Development cutoff, frozen evaluation, historical outputs, weights and defaults stay unchanged.

The added coverage signal reduced common support at 90% precision from 12 to 9; the unchanged required support is 20. There was no development cutoff and therefore no new held admissions. An empty admitted set is not a held accuracy measurement.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"coverage_correct": 1388, "coverage_identities": 1044, "coverage_rows": 1589, "dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 937, "fit_rows": 2776, "negative_fit_weight": 468.5, "positive_fit_weight": 468.5, "support_ceiling": 9, "total_fit_weight": 936.9999999999999}}`
