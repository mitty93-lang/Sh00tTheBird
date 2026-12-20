# STB-FM-0006: separate empirical confusion prior
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistributions require full license and exact launch attribution. No data, binaries, weights or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Learn independent nominated-letter, rival-letter and pair reliability tables from the same OOF training evidence. Each table shrinks to the training-global rate with 12 pseudo-observations. Blend the fixed pooled rate and unchanged four-feature logistic score equally. This is a separate generative smoothing test, not tuning earlier held decisions. The untouched development gate remains 20 decisions and 90% precision per dose; held labels are only evaluation. Synthetic doses share identities. No defaults, weights or model promotion.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "dense": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}, "mild": {"-1": [0, 0], "-2": [0, 0], "0": [0, 0], "1": [0, 0], "2": [0, 0]}}, "threshold": null, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 653, "fit_identities": 610, "fit_rows": 835, "support_ceiling": 14}}`
