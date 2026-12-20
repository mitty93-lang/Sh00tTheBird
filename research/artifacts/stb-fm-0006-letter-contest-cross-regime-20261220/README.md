# STB-FM-0006: crossed training-regime and dose consistency
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No data, weights, binaries, or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Original dose-consistency penalty remains; add a separate cross-regime penalty for the same training identity, signed dose, nominee, and rival. Within each matched group the twofold and threefold score regimes contribute equal central tendencies. Unlike feature averaging, keep the authentic OOF observations and constrain only learned numeric score variation. No development or held rows enter fitting. Cutoff uses unchanged disjoint development support 20 and precision 90% per dose. Held identities are evaluated only and reused across doses. No default/weights/model promotion.

Replay NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1266, "fit_identities": 1044, "fit_rows": 1589, "matched_cross_dose_training_groups": 250, "matched_cross_regime_training_groups": 62, "support_ceiling": 0, "total_fit_weight": 1044.0}}`
