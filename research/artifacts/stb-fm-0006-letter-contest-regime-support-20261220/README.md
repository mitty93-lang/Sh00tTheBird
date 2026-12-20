# STB-FM-0006: support-scaled training regime consistency
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Executable redistribution requires full license and exact launch attribution. No raw data, weights, binaries or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

The prior additive regime penalty depended on substantially fewer matched groups than the matched-dose term. This predeclared training-only variant scales only the regime term by regime groups / (regime groups + dose groups) while retaining the existing matched-dose term and same authentic training rows and roles. The scale is computed from OOF group counts, not from held or development labels. Disjoint development still requires support 20 at 90% precision per dose to open frozen held evaluation. Held perturbations reuse identities. No serving default or weights update.

Replay NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [41, 7], "-2": [55, 10], "0": [25, 6], "1": [43, 6], "2": [58, 8]}, "dense": {"-1": [7, 3], "-2": [17, 3], "0": [4, 3], "1": [9, 2], "2": [20, 3]}, "mild": {"-1": [31, 3], "-2": [37, 5], "0": [19, 4], "1": [32, 4], "2": [43, 7]}}, "threshold": 0.8003817500321352, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1266, "fit_identities": 1044, "fit_rows": 1589, "matched_cross_dose_training_groups": 250, "matched_cross_regime_training_groups": 62, "support_ceiling": 21, "total_fit_weight": 1044.0, "training_regime_weight": 0.1987179487179487}}`
