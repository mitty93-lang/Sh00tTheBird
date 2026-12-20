# STB-FM-0006: nominal-confidence alignment of training folds
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistributions require full license and exact launch attribution. No weights, binaries, raw data or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Evaluate whether mismatched margin scales across auxiliary training heads can alter calibration. Align each original three-fold OOF training head to the same nominal 85% confidence-rank rule using that fold's omitted training identities, without reading their labels for anchor selection. The original training features determine the calibrator; original development retains its exact default threshold, support 20 and 90% precision requirement by dose. Held tests only evaluate, and doses reuse identities. No model/defaults/weights change.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 481, "fit_identities": 448, "fit_rows": 614, "support_ceiling": 14, "training_fold_nominal_anchors": [0.20833333333333331, 0.20833333333333331, 0.20833333333333331]}}`
