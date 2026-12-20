# STB-FM-0006: matched-dose training consistency
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No raw data, binaries, weights or dependencies redistributed. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Keeping the original pooled OOF features and identity weighting, penalize logit variation among training observations only when original letter identity and nominated/rival roles are both fixed and two or more distinct doses were observed. Dose variation is regularized without assuming mismatched labels should agree. Development and held cohorts remained untouched by fitting, with unchanged cutoff qualifications: support 20 and at least 90% precision per development dose. Held doses reuse identities and serve only evaluation. No defaults, model or weights change.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [43, 7], "-2": [59, 10], "0": [25, 7], "1": [45, 8], "2": [60, 10]}, "dense": {"-1": [8, 3], "-2": [17, 3], "0": [4, 3], "1": [11, 3], "2": [21, 5]}, "mild": {"-1": [32, 3], "-2": [38, 5], "0": [19, 4], "1": [34, 5], "2": [43, 8]}}, "threshold": 0.7861794704073375, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1266, "fit_identities": 1044, "fit_rows": 1589, "matched_cross_dose_training_groups": 250, "support_ceiling": 22, "total_fit_weight": 1044.0}}`
