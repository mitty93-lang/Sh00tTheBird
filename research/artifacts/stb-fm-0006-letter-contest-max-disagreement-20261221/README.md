# STB-FM-0006: maximum head disagreement for contender preference
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Replace the mean disagreement between specialist and B heads across the two candidate letters by the larger of the two disagreements in the signed preference interactions. The overall scale agrees exactly with the existing mean-based model when the two disagreements are equal. Contender reversal still reverses only preference; symmetric coverage, training, independent development and frozen held eligibility are unchanged.

Development support fell from 22 to 20 at 90% precision. Frozen broad correct/wrong at offsets -2 through +2 was 59/8, 44/7, 22/7, 44/9 and 57/11. None reached 90%. No weights, defaults or promotion changed.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [44, 7], "-2": [59, 8], "0": [22, 7], "1": [44, 9], "2": [57, 11]}, "dense": {"-1": [8, 5], "-2": [15, 3], "0": [3, 4], "1": [9, 4], "2": [19, 7]}, "mild": {"-1": [34, 4], "-2": [38, 6], "0": [17, 4], "1": [31, 7], "2": [40, 8]}}, "threshold": 0.8019429609561276, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 20, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
