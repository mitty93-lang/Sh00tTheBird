# STB-FM-0006: head disagreement modulates contender preference
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Add three fixed interactions. Each multiplies a signed feature separating the two letter contenders by the role-invariant average disagreement of the specialist and B heads across the two letters. Thus the model can learn when source preference should matter more or less, while role reversal still swaps logits and coverage features remain unchanged. Fitting uses the same OOF training rows and independent development gates.

Common development support at 90% precision reached 22, compared with 21 for ordinary tied log loss and 17 for coverage-only ridge. Frozen broad held correct/wrong was 60/9, 44/7, 23/7, 44/9 and 58/11 at offsets -2 to +2; none reached 90%. No weights/defaults or model promotion.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [44, 7], "-2": [60, 9], "0": [23, 7], "1": [44, 9], "2": [58, 11]}, "dense": {"-1": [8, 5], "-2": [15, 3], "0": [3, 4], "1": [9, 4], "2": [20, 7]}, "mild": {"-1": [34, 4], "-2": [39, 6], "0": [18, 4], "1": [31, 7], "2": [40, 8]}}, "threshold": 0.7953036357302179, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 22, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
