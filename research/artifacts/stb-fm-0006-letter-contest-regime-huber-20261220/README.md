# STB-FM-0006: bounded-influence training regime consistency
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No weights, binaries or datasets redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Preserve the original dose penalty and fixed training-support regime share. Replace squared matched-regime logit drift with a fixed Huber penalty: quadratic up to 0.1 logit units and linear beyond. This limits the training contribution of unusually discordant regime scores without changing their role alignment or using development/held labels for fitting. The unchanged disjoint development gate is 20 decisions at 90% precision per dose. Held evaluation only; synthetic doses reuse identities. No defaults or weights change.

Replay NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [43, 7], "-2": [58, 10], "0": [25, 7], "1": [45, 8], "2": [59, 8]}, "dense": {"-1": [8, 3], "-2": [17, 3], "0": [4, 3], "1": [11, 3], "2": [21, 3]}, "mild": {"-1": [32, 3], "-2": [38, 5], "0": [19, 4], "1": [34, 5], "2": [43, 7]}}, "threshold": 0.7929228327351705, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1266, "fit_identities": 1044, "fit_rows": 1589, "matched_cross_dose_training_groups": 250, "matched_cross_regime_training_groups": 62, "support_ceiling": 21, "total_fit_weight": 1044.0, "training_regime_weight": 0.1987179487179487}}`
