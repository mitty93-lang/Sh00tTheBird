# STB-FM-0006: role offsets with evidence-direction constraints
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No weights, raw data, binaries or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Keep the original trained symmetric role/pair offsets and four continuous contested-evidence dimensions, but constrain four numeric logit directions while leaving all categorical offsets freely fitted. This differs from a shape-constrained four-feature-only fit. Train solely on pooled, identity-weighted OOF rows; use development to set one unchanged 20-support/90%-precision cutoff per dose criteria. Held data evaluates only and perturbations reuse identities. No model/default/weights change.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [41, 6], "-2": [53, 7], "0": [24, 6], "1": [43, 6], "2": [56, 8]}, "dense": {"-1": [7, 3], "-2": [15, 2], "0": [4, 3], "1": [10, 3], "2": [20, 4]}, "mild": {"-1": [31, 2], "-2": [35, 5], "0": [18, 3], "1": [33, 5], "2": [40, 6]}}, "threshold": 0.827436360428416, "train_side_calibration": {"constrained_numeric_axes": 4, "dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1266, "fit_identities": 1044, "fit_rows": 1589, "numeric_axes_at_zero": 1, "support_ceiling": 20, "total_fit_weight": 1044.0}}`
