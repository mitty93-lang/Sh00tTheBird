# STB-FM-0006: role-tied softmax with separate preference and coverage
Adam Joseph Rivers — CEO & Founder, Synthicsoft Labs LLC — https://github.com/mitty93-lang/NULLIFY

[Complete unmodified attribution license](LICENSE-SYNTHICSOFT-ATTRIBUTION) covers original source. Applicable executable redistribution requires full license and exact launch attribution. No data, weights, binaries or dependencies included. UCI Letter Recognition by David Slate is CC BY 4.0: https://archive.ics.uci.edu/dataset/59/letter.

Fit the same three-outcome contest as the earlier joint model, but constrain symmetry in the training objective. The mean of the opposing representations gives shared pair evidence; their signed difference governs preference between nominees. Shared unordered pair features cannot enter the preference score. The two contender logits are shared evidence plus or minus the learned preference, measured relative to the neither logit. A centered-difference check verifies the analytic gradient and the reversal test checks exact exchange of raw logits. Fitting consumes only the previous identity-weighted out-of-fold training views. Unchanged development and held gates apply.

At 90% precision, common development support increased from 16 to 21 and cleared the minimum of 20. The frozen broad held counts (correct/wrong) at offsets -2,-1,0,+1,+2 were 58/8, 44/7, 22/7, 44/9, 58/11; none reached 90%. This remains an engineering checkpoint, with weights and serving defaults unchanged. Exposure doses reuse the same held identities.

Replay with NumPy 2.3.5, scikit-learn 1.8.0 and SciPy 1.17.0: python -B -m unittest -q; python -B evaluate.py path/to/uci.zip.

Measured evidence: `{"development_eligible": 136, "development_observations": 6438, "eligible_by_dev_dose": [42, 39, 55], "held_added_correct_wrong": {"all": {"-1": [44, 7], "-2": [58, 8], "0": [22, 7], "1": [44, 9], "2": [58, 11]}, "dense": {"-1": [8, 5], "-2": [15, 3], "0": [3, 4], "1": [9, 4], "2": [20, 7]}, "mild": {"-1": [34, 4], "-2": [37, 6], "0": [17, 4], "1": [31, 7], "2": [40, 8]}}, "threshold": 0.7983732018016089, "train_side_calibration": {"dev_identities": 99, "dev_rows_by_dose": [42, 39, 55], "fit_correct": 1388, "fit_identities": 1044, "fit_rows": 3178, "support_ceiling": 21, "total_fit_weight": 1044.0, "training_outcomes_neither_nominee_rival": [402, 1388, 1388]}}`
