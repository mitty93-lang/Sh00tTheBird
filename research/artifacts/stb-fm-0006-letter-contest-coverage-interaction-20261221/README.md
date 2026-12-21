# STB-FM-0006: cross-source margin products for shared coverage
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires the full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition is by David Slate, CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Retain previous preference-side interactions and add products of each pair of signed source margins exclusively to the role-symmetric coverage model. The product keeps its value when both signs reverse. This tests whether the combination of source margins can inform the chance that either contender is correct. Training identities, weights, gates, and held examples remain fixed.

Common support stayed at 22 at 90% development precision. Held full counts from -2 through +2 were 58/8, 44/7, 23/7, 44/9 and 58/11. Versus the preceding preference-interaction model, strongest negative shift removed two correct additions and one erroneous addition; all other full cells were unchanged. No condition reached 90%. No model or weights/defaults changed.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [44, 7], "-2": [58, 8], "0": [23, 7], "1": [44, 9], "2": [58, 11]}, "dense": {"-1": [8, 5], "-2": [15, 3], "0": [3, 4], "1": [9, 4], "2": [20, 7]}, "mild": {"-1": [34, 4], "-2": [37, 6], "0": [18, 4], "1": [31, 7], "2": [40, 8]}}, "threshold": 0.7950602667594986, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 22, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
