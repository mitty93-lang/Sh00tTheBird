# STB-FM-0006: separate mean and spread of head disagreement
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Learn separate effects of average specialist-versus-B head disagreement and the absolute difference in disagreement across candidate letters. Interact both with each signed source margin, permitting direction-sensitive adjustment without disrupting role reversal. The preceding maximum-based variant links those signals at a fixed ratio. Coverage terms, identity-weighted OOF training, and independent development and frozen held evaluation are unchanged.

Common development support matched the maximum-based model at 20 and was below 22 for mean-only disagreement at 90% precision. Frozen full held counts from -2 through +2 were 58/8, 44/7, 22/7, 44/9 and 57/11. None reached 90%. No model, weights or defaults changed.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [44, 7], "-2": [58, 8], "0": [22, 7], "1": [44, 9], "2": [57, 11]}, "dense": {"-1": [8, 5], "-2": [15, 3], "0": [3, 4], "1": [9, 4], "2": [19, 7]}, "mild": {"-1": [34, 4], "-2": [37, 6], "0": [17, 4], "1": [31, 7], "2": [40, 8]}}, "threshold": 0.8064762643382625, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 20, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
