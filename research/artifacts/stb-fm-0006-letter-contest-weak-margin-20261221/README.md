# STB-FM-0006: weaker corroborating margin as shared coverage evidence
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Append the smaller absolute contender margin of the specialist and B heads to the shared coverage model. This separates confidence limited by the weaker corroborator from signed preference and from prior head-disagreement features. It vanishes when either corroborator has equal scores for the two labels and is invariant to swapping those labels. Same OOF training and independent development/held qualification.

Common development support fell from 22 to 21 at 90% precision. Frozen broad held correct/wrong across offsets -2 to +2 was 58/8, 44/7, 22/7, 44/9 and 57/11. The strongest positive shift admitted one fewer correct case with the same errors, and other broad cells were unchanged. No condition reached 90%. No weights or defaults changed.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [44, 7], "-2": [58, 8], "0": [22, 7], "1": [44, 9], "2": [57, 11]}, "dense": {"-1": [8, 5], "-2": [15, 3], "0": [3, 4], "1": [9, 4], "2": [19, 7]}, "mild": {"-1": [34, 4], "-2": [37, 6], "0": [17, 4], "1": [31, 7], "2": [40, 8]}}, "threshold": 0.7971630626897606, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 21, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
